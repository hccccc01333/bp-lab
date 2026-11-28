"""Strict, reusable coach-prediction benchmark construction.

This module composes existing building blocks instead of reimplementing them:

* :class:`kplbp.bench.tasks.TaskBuilder` / :data:`DEFAULT_SPLIT_WINDOWS` own the
  chronological splits, as-of discipline and draft-state reconstruction;
* :func:`kplbp.bench.tasks.build_synthetic_tasks` supplies the data-independent
  smoke path used by the test suite;
* :class:`kplbp.env.draft.HeroTable` is the single action space for every split;
* :mod:`research.datasets.validity` gates the corpus on hero-rework validity.

The output, :class:`BenchmarkBundle`, is deliberately plain: three lists of
``DecisionTask`` plus the provenance needed to make a leaderboard number a
claim rather than a rumour.  The validity axis is explicit: the default corpus
is the cleaned ``rework_tier_b`` games, never the raw archive in disguise.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterator, Mapping

import pandas as pd

from kplbp.bench.tasks import (
    DEFAULT_SPLIT_WINDOWS,
    DecisionTask,
    TaskBuilder,
    TaskSpec,
    build_synthetic_tasks,
    lagged_snapshot_date,
)
from kplbp.env.draft import HeroTable
from research.datasets.lagged_features import OBSERVABLE_GAMES, LaggedMetaRates
from research.datasets.rework_variants import (
    REWORK_VARIANT_POLICIES,
    TASK_ADJUSTMENT_POLICIES,
    resolve_variant_games_path,
    variant_task_adjustments,
)
from research.datasets.validity import (
    GAMES_ALL,
    VALIDITY_POLICIES,
    audit_validity,
)
from research.datasets.versioning import audit_version_drift

from ..protocol import (
    BENCHMARK_SPLITS,
    DATASET_VERSION,
    DEFAULT_AS_OF_DATE,
    DEFAULT_SEED,
    SPLIT_VERSION,
    validate_ruleset,
    validate_versions,
)


@dataclass
class BenchmarkBundle:
    """The frozen evaluation protocol materialised into three task lists.

    ``train`` covers dates before 2026-09-01, ``val`` is September 2026 and
    ``test`` is October 2026 (see :data:`DEFAULT_SPLIT_WINDOWS`).  ``split``
    names the primary evaluation split and ``spec`` is its ``TaskSpec``.

    ``validity`` records which data-validity gate was applied.  A caller-
    supplied ``games_path`` is always recorded as ``"custom_path"`` so a
    filtered corpus is never silently relabelled as the default tier_b pool.
    """

    train: list[DecisionTask]
    val: list[DecisionTask]
    test: list[DecisionTask]
    hero_ids: tuple[int, ...]
    table: HeroTable
    dataset_version: str
    split_version: str
    ruleset: str
    split: str
    seed: int
    warnings: list[str] = field(default_factory=list)
    data_cutoff: str = ""
    spec: TaskSpec | None = None
    validity: str = "rework_tier_b"
    games_path: str = ""
    validity_audit: dict[str, Any] = field(default_factory=dict)
    n_games_dropped: int = 0
    #: ``full_corpus`` = V1 (leaky); ``lagged`` = V2 as-of from cleaned corpus;
    #: ``asof_full`` = V4 as-of from the full observable archive.
    meta_rate_mode: str = "full_corpus"
    version_audit: dict[str, Any] = field(default_factory=dict)
    #: Effective (inclusive-start, exclusive-end) windows used to build the splits.
    split_windows: dict[str, tuple[str | None, str | None]] = field(default_factory=dict)
    #: R1 / R2 / R3 / FINAL / NOV_BLIND; FINAL is the unchanged V2 protocol.
    rolling_origin: str = "FINAL"
    #: Second corpus used for the evaluation split (blind forward test).
    eval_games_path: str = ""
    #: sha256-bearing provenance for *every* corpus actually consumed.
    corpus_provenance: dict[str, str] = field(default_factory=dict)
    #: Per-decision hero masks / sample weights, keyed by split.  Populated only
    #: when ``apply_task_adjustments=True``; the caller MUST pass them to fit.
    task_adjustments: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def eval_tasks(self) -> list[DecisionTask]:
        """Tasks of the primary evaluation split."""
        return getattr(self, self.split)

    def tasks_for(self, split: str) -> list[DecisionTask]:
        """Return one split by name; reject unknown names."""
        if split not in BENCHMARK_SPLITS:
            raise ValueError(f"unknown split={split!r}; supported={list(BENCHMARK_SPLITS)}")
        return getattr(self, split)


SplitWindow = tuple[str | None, str | None]


def _normalise_split_windows(
    windows: Mapping[str, SplitWindow] | None,
) -> dict[str, SplitWindow]:
    """Validate a custom window mapping and fill unspecified splits from default.

    A caller-supplied mapping must declare at least ``train`` / ``val`` / ``test``;
    ``forward`` (and any other key already present in ``DEFAULT_SPLIT_WINDOWS``)
    is inherited.  Windows are (inclusive start, exclusive end); ``None`` means
    open-ended.  Rejecting malformed windows here keeps the leakage audit honest.
    """
    if windows is None:
        return {name: tuple(window) for name, window in DEFAULT_SPLIT_WINDOWS.items()}
    supplied = {str(name): tuple(window) for name, window in windows.items()}
    missing = {"train", "val", "test"} - set(supplied)
    if missing:
        raise ValueError(f"split_windows missing splits: {sorted(missing)}")
    effective = {
        name: tuple(supplied.get(name, tuple(window)))
        for name, window in DEFAULT_SPLIT_WINDOWS.items()
    }
    effective.update(supplied)
    for name, window in effective.items():
        if len(window) != 2:
            raise ValueError(f"split_windows[{name!r}] must be (start, end)")
        lo, hi = window
        if lo is not None and hi is not None and lo >= hi:
            raise ValueError(f"split_windows[{name!r}] has start >= end: {window}")
    return effective


@contextmanager
def split_windows_scope(windows: Mapping[str, SplitWindow] | None) -> Iterator[None]:
    """Temporarily install custom windows into the shared kernel mapping.

    ``kplbp.bench.tasks.TaskBuilder`` and ``research.evaluation.audit_leakage``
    both read the module-level ``DEFAULT_SPLIT_WINDOWS`` *object*.  Mutating that
    object in place (rather than rebinding a name) lets rolling origins and blind
    tests use their own windows without editing the kernel/evaluation packages.
    The original contents are always restored in ``finally``.
    """
    from kplbp.bench.tasks import DEFAULT_SPLIT_WINDOWS as shared_windows

    if not windows:
        yield
        return
    saved = dict(shared_windows)
    shared_windows.clear()
    shared_windows.update(windows)
    try:
        yield
    finally:
        shared_windows.clear()
        shared_windows.update(saved)


def _window_end_as_of(split: str, windows: Mapping[str, SplitWindow] | None = None) -> str:
    """Last calendar day of a split's (inclusive-start, exclusive-end) window."""
    window = (windows or DEFAULT_SPLIT_WINDOWS)[split]
    end = window[1]
    if end is None:
        return DEFAULT_AS_OF_DATE
    return (date.fromisoformat(end) - timedelta(days=1)).isoformat()


def _split_spec(
    split: str,
    *,
    as_of_date: str,
    sample_limit: int | None,
    seed: int,
) -> TaskSpec:
    """Build the spec for one split.

    ``bo=0`` / ``ban_count=0`` mean "any".  Under ``kpl_global_bp`` both the
    4-ban and 5-ban eras are admitted and the actual values are recorded on
    every :class:`DecisionTask` (``bo``, ``ban_count``) rather than silently
    filtered away.
    """
    return TaskSpec(
        name=f"coach_prediction/{split}",
        bo=0,
        ban_count=0,
        global_bp=True,
        blind_game7=True,
        info_mode="full",
        horizon="single_hand",
        split=split,  # type: ignore[arg-type]
        as_of_date=as_of_date,
        sample_limit=sample_limit,
        seed=seed,
    )


def _split_as_of_dates(
    split: str,
    as_of_date: str,
    windows: Mapping[str, SplitWindow] | None = None,
) -> dict[str, str]:
    """Use the caller's as-of for the primary split; derive the others."""
    return {
        name: as_of_date if name == split else _window_end_as_of(name, windows)
        for name in BENCHMARK_SPLITS
    }


def _blind_as_of_check(
    *,
    as_of_date: str,
    windows: Mapping[str, SplitWindow],
    eval_games: Any,
    synthetic: bool,
) -> None:
    """A November blind test must use the last November snapshot, lag >= 2d.

    ``TaskSpec`` already enforces ``snapshot_lag_days >= 2``; this guard makes
    the as-of date itself explicit so a blind result can never quietly use an
    October snapshot against a November holdout.
    """
    start = windows["test"][0]
    if start is None or start < "2026-11-01" or synthetic:
        return
    allowed = {"2026-11-30"}
    if eval_games is not None:
        days = pd.to_datetime(eval_games["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        last = str(days.dropna().max()) if len(days.dropna()) else ""
        if last.startswith("2026-11"):
            allowed.add(last)
    if as_of_date not in allowed:
        raise ValueError(
            f"November blind test requires as_of_date in {sorted(allowed)}; got {as_of_date!r}"
        )


def _check_validity_policy(validity: str, *, apply_task_adjustments: bool = False) -> None:
    """Reject policies the standard runner cannot honour, then validate the name.

    The rework-aware runner opts in with ``apply_task_adjustments=True``: masks
    and weights are then materialised on the bundle (never silently dropped).
    Every other caller still gets the loud V1 rejection.
    """
    if validity in TASK_ADJUSTMENT_POLICIES and not apply_task_adjustments:
        raise NotImplementedError(
            f"validity={validity!r} has prepared data files but V1 cannot honour it: "
            "TaskBuilder has no hero-mask / sample-weight channel, so "
            "loading those files would silently ignore the mask or the weights. Use the "
            "rework-aware runner (research.experiments.rework_runner), which materialises "
            "and passes both arrays to fit(), or use rework_tier_b / rework_tier_a for "
            "supported game-level filtering and unfiltered as a sensitivity arm."
        )
    known = set(VALIDITY_POLICIES) | set(REWORK_VARIANT_POLICIES)
    if validity not in known:
        raise ValueError(
            f"unknown validity policy {validity!r}; expected one of {sorted(known)}"
        )


def _path_record(resolved: Path, *, custom: bool) -> str:
    """Fingerprint an explicitly supplied corpus; name the default corpus."""
    if not custom:
        return str(resolved)
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()[:16]
    return f"{resolved} (sha256:{digest})"


def _dropped_game_count(resolved: Path) -> int:
    """Games removed from the unfiltered archive by this validity policy."""
    n_all = len(pd.read_parquet(GAMES_ALL, columns=["date"]))
    n_selected = len(pd.read_parquet(resolved, columns=["date"]))
    return max(0, n_all - n_selected)


def _record_asof_meta_provenance(
    provenance: dict[str, str],
    validity_audit: dict[str, Any],
    *,
    meta_rate_mode: str,
    observable_path: Path,
    eval_path: Path | None,
) -> None:
    """Fingerprint the source files actually consumed by as-of meta features.

    ``games_path`` fingerprints task/validity data.  In ``asof_full`` mode that
    is not enough: rates come from ``OBSERVABLE_GAMES``, and a dual-corpus run
    derives the evaluation split's rates from ``eval_path`` instead.  Record
    both sources even when their paths happen to coincide with a task corpus.
    """
    if meta_rate_mode == "asof_full":
        provenance["meta_asof_full"] = _path_record(observable_path, custom=True)
        validity_audit["meta_rate_source"] = provenance["meta_asof_full"]
    if eval_path is not None:
        provenance["eval_meta"] = _path_record(eval_path, custom=True)
        validity_audit["eval_meta_rate_source"] = provenance["eval_meta"]


def _build_real_bundle(
    *,
    games_path: str | Path | None,
    validity: str,
    meta_rate_mode: str,
    split: str,
    as_of_date: str,
    sample_limit: int | None,
    seed: int,
    dataset_version: str,
    split_version: str,
    warnings: list[str],
    split_windows: dict[str, SplitWindow],
    eval_games_path: str | Path | None,
    rolling_origin: str,
    blind_test: bool,
    apply_task_adjustments: bool = False,
) -> BenchmarkBundle:
    """Construct the three splits from one or two validity-gated corpora."""
    _check_validity_policy(validity, apply_task_adjustments=apply_task_adjustments)
    custom = games_path is not None
    resolved = resolve_variant_games_path(validity, games_path)
    recorded_validity = "custom_path" if custom else validity
    dual = eval_games_path is not None
    # A two-corpus run fingerprints BOTH files: a single sha256 would imply a
    # single-corpus validity claim we are explicitly not making.
    path_record = _path_record(resolved, custom=custom or dual)
    provenance = {"train_val": path_record}

    games = pd.read_parquet(resolved)
    audit_tier = "tier_a" if validity == "rework_tier_a" else "tier_b"
    # The audit uses the effective (possibly rolling/blind) windows, never the
    # hard-coded ones: a rolling origin must not inherit a V2 stale-rate claim.
    validity_audit = audit_validity(games, tier=audit_tier, split_windows=split_windows)
    n_dropped = _dropped_game_count(resolved)

    eval_games: pd.DataFrame | None = None
    eval_resolved: Path | None = None
    if eval_games_path is not None:
        eval_resolved = Path(eval_games_path)
        if not eval_resolved.exists():
            raise FileNotFoundError(f"eval_games_path does not exist: {eval_resolved}")
        eval_games = pd.read_parquet(eval_resolved)
        provenance["eval"] = _path_record(eval_resolved, custom=True)
        # Two corpora means no single-corpus validity claim is defensible.
        recorded_validity = f"dual_corpus/{recorded_validity}"
        warnings.append(
            "dual-corpus benchmark: train/val from "
            f"{provenance['train_val']}, evaluation split from {provenance['eval']}. "
            "No single-corpus rework-tier claim is made."
        )
    _blind_as_of_check(
        as_of_date=as_of_date,
        windows=split_windows,
        eval_games=eval_games,
        synthetic=False,
    )
    if blind_test and eval_games is None:
        raise ValueError("blind_test requires eval_games_path")

    if custom:
        warnings.append(
            "games_path was supplied explicitly; validity is recorded as "
            f"'{recorded_validity}' ({path_record}). No rework-tier claim is made."
        )
    if meta_rate_mode in ("lagged", "asof_full"):
        validity_audit["meta_rate_asof_leak"] = False
        validity_audit["meta_rate_mode"] = meta_rate_mode
        meta_source = (
            "full observable archive (no retrospective rework filter)"
            if meta_rate_mode == "asof_full"
            else "validity-filtered training corpus"
        )
        validity_audit["meta_rate_note"] = (
            f"pick/ban rates rebuilt per decision date using games dated <= as_of-2d; "
            f"source corpus = {meta_source}"
        )
        if meta_rate_mode == "asof_full":
            # Tasks and validity filtering use ``resolved``, but V4 meta rates
            # read a second corpus.  The helper records the files actually
            # consumed, including the static table underpinning task features.
            _record_asof_meta_provenance(
                provenance,
                validity_audit,
                meta_rate_mode=meta_rate_mode,
                observable_path=OBSERVABLE_GAMES,
                eval_path=eval_resolved,
            )
        validity_audit["role_annotation_asof"] = False
        warnings.append(
            f"meta_rate_mode={meta_rate_mode}: per-decision as-of pick/ban rates replace "
            "heroes.parquet full-corpus rates; role annotations are static (undated "
            "hero_role_patch.json is not applied to heroes.parquet, so no dated role "
            "leak was introduced)"
        )
    elif validity_audit.get("meta_rate_asof_leak"):
        warnings.append(
            "meta_rate_asof_leak: "
            f"{validity_audit.get('meta_rate_note', 'unlagged corpus meta rates')} "
            "(documented V1 limitation)"
        )
    warnings.append(
        f"validity={recorded_validity}: stale_game_rate="
        f"{validity_audit.get('stale_game_rate', float('nan')):.3f}, "
        f"n_games_dropped={n_dropped}"
    )

    builder = TaskBuilder(games_path=resolved)
    eval_builder = TaskBuilder(games_path=eval_resolved) if eval_resolved is not None else None
    as_of = _split_as_of_dates(split, as_of_date, split_windows)
    tasks: dict[str, list[DecisionTask]] = {}
    specs: dict[str, TaskSpec] = {}
    for name in BENCHMARK_SPLITS:
        spec = _split_spec(name, as_of_date=as_of[name], sample_limit=sample_limit, seed=seed)
        specs[name] = spec
        active = eval_builder if (eval_builder is not None and name == split) else builder
        result = active.build(spec)
        tasks[name] = result.tasks
        warnings.extend(f"[{name}] {w}" for w in result.warnings)

    if meta_rate_mode in ("lagged", "asof_full"):
        if meta_rate_mode == "asof_full":
            # V4: build meta rates from the full observable archive, not from the
            # retrospective rework-filtered corpus used to construct tasks.
            lagged = LaggedMetaRates.from_observable_games(builder.hero_ids)
            eval_lagged = (
                LaggedMetaRates.from_games(eval_games, eval_builder.hero_ids)
                if eval_games is not None and eval_builder is not None
                else None
            )
        else:
            lagged = LaggedMetaRates.from_games(games, builder.hero_ids)
            eval_lagged = (
                LaggedMetaRates.from_games(eval_games, eval_builder.hero_ids)
                if eval_games is not None and eval_builder is not None
                else None
            )
        for name in BENCHMARK_SPLITS:
            rates = eval_lagged if (eval_lagged is not None and name == split) else lagged
            table_base = eval_builder.table if (rates is eval_lagged) else builder.table
            for task in tasks[name]:
                table, snapshot = rates.table_for(task.as_of_date, table_base)
                task.state.hero_table = table
                task.meta["meta_rate_mode"] = meta_rate_mode
                task.meta["meta_rate_snapshot_date"] = snapshot
    version_audit = audit_version_drift(
        [task for name in BENCHMARK_SPLITS for task in tasks[name]]
    )

    task_adjustments: dict[str, dict[str, Any]] = {}
    if apply_task_adjustments and validity in TASK_ADJUSTMENT_POLICIES:
        for name in BENCHMARK_SPLITS:
            adjusted = variant_task_adjustments(validity, tasks[name], games)
            task_adjustments[name] = adjusted
            warnings.append(
                f"[{name}] per-decision adjustments materialised: {adjusted['note']} "
                f"({adjusted['audit']}); the caller must pass these to fit()"
            )

    return BenchmarkBundle(
        train=tasks["train"],
        val=tasks["val"],
        test=tasks["test"],
        hero_ids=builder.hero_ids,
        table=builder.table,
        meta_rate_mode=meta_rate_mode,
        version_audit=version_audit,
        dataset_version=dataset_version,
        split_version=split_version,
        ruleset="kpl_global_bp",
        split=split,
        seed=seed,
        warnings=warnings,
        data_cutoff=builder.data_cutoff,
        spec=specs[split],
        validity=recorded_validity,
        games_path=path_record,
        validity_audit=validity_audit,
        n_games_dropped=n_dropped,
        split_windows=dict(split_windows),
        rolling_origin=rolling_origin,
        eval_games_path=str(eval_resolved) if eval_resolved is not None else "",
        corpus_provenance=provenance,
        task_adjustments=task_adjustments,
    )


def _synthetic_validity_audit(tasks: dict[str, list[DecisionTask]]) -> dict[str, Any]:
    """A truthful, zero-contamination audit for synthetic heroes."""
    return {
        "tier": "tier_b",
        "n_games": sum(len(v) for v in tasks.values()),
        "n_stale_games": 0,
        "stale_game_rate": 0.0,
        "by_split": {
            name: {"n": len(v), "n_stale": 0, "stale_rate": 0.0}
            for name, v in tasks.items()
        },
        "top_stale_heroes": [],
        "meta_rate_asof_leak": False,
        "meta_rate_note": (
            "synthetic heroes use seeded rates, not heroes.parquet; no corpus leak"
        ),
        "rework_source": "n/a (synthetic)",
    }


def _stamp_synthetic_task(
    task: DecisionTask,
    spec: TaskSpec,
    as_of_date: str,
) -> None:
    """Give a synthetic decision a split-consistent as-of / snapshot pair."""
    task.spec = spec
    task.as_of_date = as_of_date
    task.snapshot_date = lagged_snapshot_date(as_of_date, spec.snapshot_lag_days)


def _build_synthetic_bundle(
    *,
    split: str,
    as_of_date: str,
    sample_limit: int | None,
    seed: int,
    n_decisions: int,
    dataset_version: str,
    split_version: str,
    games_path: str | Path | None,
    validity: str,
    meta_rate_mode: str,
    warnings: list[str],
    split_windows: dict[str, SplitWindow],
    eval_games_path: str | Path | None,
    rolling_origin: str,
    blind_test: bool,
) -> BenchmarkBundle:
    """Construct the data-independent smoke bundle.

    One synthetic batch is generated with a fixed seed and cut into three
    chronological chunks (one per split).  Series and decision IDs are namespaced
    by split so a cluster never straddles two splits, and tasks are restamped
    with split-appropriate as-of dates.  Validity is bypassed: synthetic heroes
    have no rework history.
    """
    if n_decisions < 1:
        raise ValueError("n_decisions must be positive")
    if games_path is not None:
        warnings.append("synthetic benchmark: games_path ignored")
    if eval_games_path is not None:
        warnings.append("synthetic benchmark: eval_games_path ignored (no corpus is read)")
    if blind_test:
        warnings.append("synthetic benchmark: blind_test has no corpus to hold out")
    if validity != "rework_tier_b":
        warnings.append(
            f"synthetic benchmark: validity={validity!r} ignored; recorded as 'synthetic'"
        )
    if meta_rate_mode != "full_corpus":
        warnings.append(
            f"synthetic benchmark: meta_rate_mode={meta_rate_mode!r} ignored "
            "(seeded synthetic rates, no corpus leak)"
        )
    as_of = _split_as_of_dates(split, as_of_date, split_windows)
    specs = {
        name: _split_spec(name, as_of_date=as_of[name], sample_limit=None, seed=seed)
        for name in BENCHMARK_SPLITS
    }
    result = build_synthetic_tasks(
        n_decisions * len(BENCHMARK_SPLITS),
        seed,
        spec=specs["test"],
    )
    tasks: dict[str, list[DecisionTask]] = {name: [] for name in BENCHMARK_SPLITS}
    for offset, name in enumerate(BENCHMARK_SPLITS):
        chunk = result.tasks[offset * n_decisions : (offset + 1) * n_decisions]
        for task in chunk:
            _stamp_synthetic_task(task, specs[name], as_of[name])
            task.series_id = f"{name}/{task.series_id}"
            task.decision_id = f"{name}/{task.decision_id}"
            tasks[name].append(task)

    if sample_limit is not None:
        for name in BENCHMARK_SPLITS:
            if len(tasks[name]) > sample_limit:
                tasks[name] = tasks[name][:sample_limit]
                warnings.append(
                    f"[synthetic][{name}] capped at {sample_limit} decisions (sample_limit)"
                )

    warnings.extend(result.warnings)
    warnings.append(
        "synthetic benchmark: series were restamped with split as-of dates; "
        "no scientific conclusion may be drawn from synthetic scores"
    )
    return BenchmarkBundle(
        train=tasks["train"],
        val=tasks["val"],
        test=tasks["test"],
        hero_ids=tuple(result.hero_ids),
        table=result.table,
        dataset_version=dataset_version,
        split_version=split_version,
        ruleset="kpl_global_bp",
        split=split,
        seed=seed,
        warnings=warnings,
        data_cutoff=f"{as_of[split]} (synthetic, n_decisions={n_decisions}, seed={seed})",
        spec=specs[split],
        validity="synthetic",
        games_path="synthetic://none",
        validity_audit=_synthetic_validity_audit(tasks),
        n_games_dropped=0,
        meta_rate_mode="synthetic",
        version_audit={"n_decisions": sum(len(v) for v in tasks.values()),
                       "note": "synthetic heroes have no version history"},
        split_windows=dict(split_windows),
        rolling_origin=rolling_origin,
        eval_games_path=str(eval_games_path) if eval_games_path is not None else "",
        corpus_provenance={"train_val": "synthetic://none"},
    )


def build_benchmark(
    *,
    dataset_version: str = DATASET_VERSION,
    split_version: str = SPLIT_VERSION,
    ruleset: str = "kpl_global_bp",
    split: str = "test",
    as_of_date: str = DEFAULT_AS_OF_DATE,
    games_path: str | Path | None = None,
    sample_limit: int | None = None,
    seed: int = DEFAULT_SEED,
    synthetic: bool = False,
    n_decisions: int = 120,
    validity: str = "rework_tier_b",
    meta_rate_mode: str = "full_corpus",
    split_windows: Mapping[str, SplitWindow] | None = None,
    eval_games_path: str | Path | None = None,
    rolling_origin: str = "FINAL",
    blind_test: bool = False,
    apply_task_adjustments: bool = False,
) -> BenchmarkBundle:
    """Build the reusable coach-prediction benchmark bundle.

    Parameters
    ----------
    dataset_version, split_version:
        Frozen identifiers.  Unknown values are rejected rather than ignored.
    ruleset:
        ``kpl_global_bp`` only; the other two markers raise
        :class:`NotImplementedError` (see :mod:`research.benchmarks.protocol`).
    split:
        Primary evaluation split; ``train`` / ``val`` / ``test``.
    as_of_date:
        As-of date for the primary split (default ``2026-10-31`` for ``test``).
        Other splits use the last day of their window.  The >= 2 day snapshot
        lag is enforced downstream by :func:`lagged_snapshot_date`.
    games_path:
        Optional parquet path; ``None`` resolves via ``validity`` (default:
        cleaned tier_b corpus).  Supplying a path sets ``validity`` to
        ``"custom_path"`` on the bundle and records its sha256.
    sample_limit:
        Smoke-test cap applied per split.  Sampling is sorted by date within a
        split, so chronological order is never broken; the cap is recorded in
        ``BenchmarkBundle.warnings``.
    seed:
        RNG seed.  Each split is built by a separate ``TaskBuilder.build``
        call with its own RNG stream, never one shared shuffled pool.
    synthetic, n_decisions:
        When ``synthetic=True``, skip all data access and generate
        ``n_decisions`` deterministic decisions per split.  Use this in tests.
    validity:
        ``rework_tier_b`` (default), ``rework_tier_a`` or ``unfiltered``.
        ``hero_mask_tier_b`` / ``soft_tier_b`` are not honoured by V1 and raise
        :class:`NotImplementedError`.  Synthetic mode records ``"synthetic"``.
    meta_rate_mode:
        ``full_corpus`` (V1 default, leaky), ``lagged`` (V2 as-of rates from the
        validity-filtered corpus) or ``asof_full`` (V4: as-of rates from the full
        observable archive, without a retrospective rework filter).  Both as-of
        modes only use games dated at most ``d-2`` and clear the
        ``meta_rate_asof_leak`` flag; the chosen mode is recorded on each task
        and on the bundle.
    split_windows:
        Optional ``split -> (inclusive start, exclusive end)`` override.  When
        ``None`` (the default) the frozen V2 windows are used and the produced
        bundle is bit-identical to the pre-rolling implementation.  Custom
        windows are installed for both task construction and the validity
        audit via :func:`split_windows_scope`.
    eval_games_path:
        Optional second corpus.  Train/val come from ``games_path`` and the
        primary split from this corpus; both are sha256-fingerprinted and the
        bundle records ``dual_corpus/...`` validity rather than one tier claim.
        A November primary window requires ``as_of_date`` of 2026-11-30 (or the
        last November date in the eval corpus) and a >= 2 day snapshot lag.
    rolling_origin:
        Provenance label (R1 / R2 / R3 / FINAL / NOV_BLIND).  No behaviour is
        inferred from the label alone; behaviour is driven by ``split_windows``.
    blind_test:
        Reject a missing eval corpus; synthetic blind tests are rejected by
        preflight and are only ever smoke-recorded here.
    apply_task_adjustments:
        Opt in to materialising per-decision hero masks / sample weights for
        hero_mask_tier_b / soft_tier_b / rework_hero_soft_b /
        rework_global_hero_soft_b.  The default (False) keeps the standard V1
        runner's loud rejection of those policies, so a mask or weight can
        never be silently ignored.  When True the arrays are stored on the
        bundle and MUST be forwarded to the model's ``fit`` by the caller.

    Returns
    -------
    BenchmarkBundle
        Three chronologically separated task lists plus provenance.
    """
    validate_versions(dataset_version, split_version)
    validate_ruleset(ruleset)
    if split not in BENCHMARK_SPLITS:
        raise ValueError(f"unsupported split={split!r}; supported={list(BENCHMARK_SPLITS)}")
    if sample_limit is not None and sample_limit < 1:
        raise ValueError("sample_limit must be a positive integer or None")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if meta_rate_mode not in ("full_corpus", "lagged", "asof_full"):
        raise ValueError(
            f"unknown meta_rate_mode={meta_rate_mode!r}; "
            "expected 'full_corpus', 'lagged' or 'asof_full'"
        )

    effective_windows = _normalise_split_windows(split_windows)
    custom = split_windows is not None or eval_games_path is not None
    warnings: list[str] = []
    if custom:
        lo, hi = effective_windows[split]
        if hi is not None and as_of_date >= hi:
            corrected = (date.fromisoformat(hi) - timedelta(days=1)).isoformat()
            warnings.append(
                f"as_of_date={as_of_date} outside {split} window; using {corrected} "
                "(window end) so the leakage audit cannot flag an out-of-window task"
            )
            as_of_date = corrected
        elif lo is not None and as_of_date < lo:
            as_of_date = lo
            warnings.append(f"as_of_date was before split window start {lo}; using {lo}")
    # The scope also covers the validity audit and (in the runner) the leakage
    # audit, so rolling windows are never silently checked against V2 dates.
    with split_windows_scope(effective_windows if custom else None):
        if synthetic:
            return _build_synthetic_bundle(
                split=split,
                as_of_date=as_of_date,
                sample_limit=sample_limit,
                seed=seed,
                n_decisions=n_decisions,
                dataset_version=dataset_version,
                split_version=split_version,
                games_path=games_path,
                validity=validity,
                meta_rate_mode=meta_rate_mode,
                warnings=warnings,
                split_windows=effective_windows,
                eval_games_path=eval_games_path,
                rolling_origin=rolling_origin,
                blind_test=blind_test,
            )
        _check_validity_policy(validity, apply_task_adjustments=apply_task_adjustments)
        return _build_real_bundle(
            games_path=games_path,
            validity=validity,
            meta_rate_mode=meta_rate_mode,
            split=split,
            as_of_date=as_of_date,
            sample_limit=sample_limit,
            seed=seed,
            dataset_version=dataset_version,
            split_version=split_version,
            warnings=warnings,
            split_windows=effective_windows,
            eval_games_path=eval_games_path,
            rolling_origin=rolling_origin,
            blind_test=blind_test,
            apply_task_adjustments=apply_task_adjustments,
        )
