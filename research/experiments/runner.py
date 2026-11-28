"""Registration -> preflight -> train -> evaluate -> verdict -> archive.

The runner writes exactly five files per experiment:
``config.yaml``, ``metrics.json``, ``predictions.parquet``,
``model_metadata.json`` and ``comparison.md``.

Verdict rule (see :func:`classify_verdict`): an invalid preflight, a raised
algorithm, or a failed leakage audit gives ``invalid``; an unwireable deployed
baseline gives ``pending_reproduction``; fewer than 8 independent series
clusters (or an inconclusive paired CI) gives ``insufficient_evidence``; a
paired CI excluding zero with a positive delta gives ``supports_improvement``;
otherwise ``no_gain``.  A significant *negative* delta is also ``no_gain`` —
this lab does not award a "harm" label, it records the direction in the CI.

Data validity is a first-class axis: V1 runs on ``rework_tier_b`` by default,
records the corpus/audit provenance, and (for A01 only) re-evaluates the very
same fitted policy on ``unfiltered`` as a cheap sensitivity arm.  A declared
``meta_rate_asof_leak`` adds a caveat to any positive claim; stale games in
the reported test split force ``invalid``.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from research import RESEARCH_LAB_VERSION
from research.core.candidate_policy import FULL_LEGAL_POOL
from research.core.interfaces import Prediction, from_prob_vector
from research.experiments.preflight import call_supported, lazy_import, preflight
from research.experiments.registry import ExperimentRegistry, short_key

MIN_CLUSTERS = 8
DEFAULT_OUT_DIR = Path("reports/research_lab")


class _RunnerStop(Exception):
    """Internal control flow: stop the pipeline with an explicit status."""

    def __init__(self, status: str, verdict: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.verdict = verdict
        self.reason = reason


#: Source, configuration, and launch-script files that can affect a runner
#: result, including the sibling ``src/`` package that owns task semantics.
_PROVENANCE_SOURCE_PATHS = ("research", "src/kplbp", "scripts", "dapan_bp/scripts")
_PROVENANCE_SOURCE_SUFFIXES = frozenset({".py", ".yaml", ".yml"})
_PROVENANCE_ROOT_CONFIG_FILES = ("pyproject.toml",)
_PROVENANCE_MANIFEST_VERSION = 2
_PROVENANCE_DEPENDENCIES = (
    "numpy",
    "pandas",
    "pyarrow",
    "torch",
    "lightgbm",
    "scipy",
    "scikit-learn",
)


def _package_versions() -> dict[str, str | None]:
    """Record installed distribution versions; an absent package is ``None``."""
    versions: dict[str, str | None] = {}
    for package in _PROVENANCE_DEPENDENCIES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _run_git(root: Path, *args: str) -> str:
    """Return stripped Git output, or an empty string if Git is unavailable."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _source_hash(root: Path) -> tuple[str, dict[str, str]]:
    """Hash tracked plus untracked source/config files under execution paths.

    Git HEAD alone identifies only committed code.  Including every current
    Python/YAML file (even an untracked replacement module or config) lets a
    dirty archive identify the bytes that actually produced its results.
    File-level hashes are retained so archives can be diffed without access to
    this checkout.  Root-level ``.toml`` is included explicitly rather than
    recursively hashing unrelated tooling configuration.
    """
    digest = hashlib.sha256()
    manifest: dict[str, str] = {}
    try:
        candidates = sorted(
            {
                path.resolve()
                for base in _PROVENANCE_SOURCE_PATHS
                for path in (root / base).rglob("*")
                if path.is_file() and path.suffix.lower() in _PROVENANCE_SOURCE_SUFFIXES
            }
            | {
                (root / name).resolve()
                for name in _PROVENANCE_ROOT_CONFIG_FILES
                if (root / name).is_file()
            }
        )
    except OSError:
        return "", {}
    for path in candidates:
        try:
            relative = path.relative_to(root).as_posix()
            content = path.read_bytes()
        except (OSError, ValueError):
            continue
        file_hash = hashlib.sha256(content).hexdigest()
        manifest[relative] = file_hash
        digest.update(f"{relative}\0{file_hash}\n".encode())
    return digest.hexdigest() if manifest else "", manifest


def _git_provenance(root: Path | None = None) -> dict[str, Any]:
    """Record the commit and a fingerprint of the source actually executed.

    ``dirty_worktree`` covers both tracked and untracked paths.  The Git status
    is useful diagnostics, while the source hash is the authoritative record
    for uncommitted edits.  Missing Git metadata is recorded, never guessed.
    """
    start = (root or Path(__file__).resolve().parents[2]).resolve()
    commit = _run_git(start, "rev-parse", "HEAD")
    if not commit:
        # Small exported checkouts may contain .git without a usable Git CLI.
        try:
            head = (start / ".git" / "HEAD").read_text(encoding="utf-8").strip()
            if head.startswith("ref: "):
                ref = head[5:].strip()
                head = (start / ".git" / ref).read_text(encoding="utf-8").strip()
            commit = head
        except (OSError, UnicodeError):
            commit = ""
    status = _run_git(start, "status", "--porcelain=v1", "--untracked-files=all")
    worktree = _run_git(start, "rev-parse", "--show-toplevel")
    dirty = bool(status) if worktree else None
    source_hash, file_hashes = _source_hash(start)
    return {
        "commit": commit,
        "commit_short": commit[:12],
        "dirty_worktree": dirty,
        "status_porcelain": status.splitlines(),
        "worktree": worktree,
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "package_versions": _package_versions(),
        "source_manifest_version": _PROVENANCE_MANIFEST_VERSION,
        "source_paths": list(_PROVENANCE_SOURCE_PATHS),
        "source_suffixes": sorted(_PROVENANCE_SOURCE_SUFFIXES),
        "root_config_files": list(_PROVENANCE_ROOT_CONFIG_FILES),
        "source_hash": source_hash,
        "source_file_hashes": file_hashes,
    }


def _git_commit(root: Path | None = None) -> str:
    """Best-effort full Git commit hash (empty when no repository is available)."""
    provenance = _git_provenance(root)
    return str(provenance["commit"])


def _baseline_unavailable(cfg: Mapping[str, Any], tasks: Sequence[Any], reason: str) -> _RunnerStop:
    """Block an A01 comparison without a usable held-out archive."""
    baseline = str(cfg.get("baseline", "A01"))
    requested = str(cfg.get("a01_predictions_path") or "")
    source = requested or "default <out_dir>/BP-A-REC-001/predictions.parquet"
    mode = str(cfg.get("meta_rate_mode", "full_corpus"))
    origin = str(cfg.get("rolling_origin", "FINAL"))
    as_of = str(cfg.get("as_of_date", "2026-10-31"))
    raise _RunnerStop(
        "unavailable",
        "pending_reproduction",
        f"A01 baseline is not comparable: {reason}. Requested archive: {source}; "
        f"evaluation protocol: split='test', meta_rate_mode={mode!r}, "
        f"rolling_origin={origin!r}, as_of_date={as_of!r}. No fresh-fit or uniform "
        f"substitution was used for the {baseline!r} comparison. Run the matching "
        "held-out A01 protocol first and provide its predictions.parquet "
        "(set a01_predictions_path for an explicit archive).",
    )


def _validate_archived_a01(frame: pd.DataFrame, tasks: Sequence[Any]) -> None:
    """Require one archived, legal-pool prediction for every evaluation task."""
    required = {"decision_id", "candidate_ids", "scores", "ranking", "candidate_policy"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"archive is missing required columns: {missing}")
    if frame["decision_id"].duplicated().any():
        raise ValueError("archive contains duplicate decision_id values")
    wanted = [getattr(task, "decision_id", None) for task in tasks]
    if any(decision_id is None for decision_id in wanted):
        raise ValueError("an evaluation task has no decision_id")
    archived = set(frame["decision_id"].tolist())
    absent = [decision_id for decision_id in wanted if decision_id not in archived]
    if absent:
        raise ValueError(
            f"archive is missing {len(absent)}/{len(wanted)} evaluation decisions "
            f"(first: {absent[0]!r})"
        )
    if not tasks:
        return
    policies = set(frame["candidate_policy"].dropna().astype(str))
    if policies != {"full_legal_pool"}:
        raise ValueError(
            f"archive candidate_policy must be full_legal_pool, got {sorted(policies)}"
        )
    task_by_id = {task.decision_id: task for task in tasks}
    for row in frame.loc[frame["decision_id"].isin(task_by_id)].itertuples(index=False):
        task = task_by_id[row.decision_id]
        ids = tuple(int(x) for x in row.candidate_ids)
        scores = tuple(float(x) for x in row.scores)
        ranking = tuple(int(x) for x in row.ranking)
        if len(ids) != len(scores) or len(ids) != len(ranking):
            raise ValueError(f"archive prediction lengths differ for {row.decision_id!r}")
        expected_ids = _hero_ids(task)
        expected_legal = {
            expected_ids[i] for i in np.flatnonzero(np.asarray(task.legal_mask, dtype=bool))
        }
        if len(ids) != len(set(ids)) or set(ids) != expected_legal:
            raise ValueError(
                f"archive candidates do not match the legal action set for "
                f"{row.decision_id!r}"
            )
        if ranking != tuple(range(1, len(ids) + 1)):
            raise ValueError(f"archive ranking is not ordered 1..N for {row.decision_id!r}")


def _hero_ids(task: Any) -> tuple[int, ...]:
    """DecisionTask has no ``hero_ids`` attribute; read it from the hero table."""
    ids = getattr(task, "hero_ids", None)
    if ids is None:
        table = getattr(getattr(task, "state", None), "hero_table", None)
        ids = getattr(table, "hero_ids", None)
    if ids is None:
        raise ValueError("task exposes neither hero_ids nor state.hero_table.hero_ids")
    return tuple(int(h) for h in ids)


def _uniform_predictions(tasks: Sequence[Any], *, latency_ms: float = 0.0) -> list[Prediction]:
    """Uniform over the legal mask: the reference arm for A01."""
    out: list[Prediction] = []
    for task in tasks:
        ids = _hero_ids(task)
        mask = np.asarray(task.legal_mask, dtype=bool)
        legal = np.flatnonzero(mask)
        if len(legal) == 0:
            raise ValueError(f"{getattr(task, 'decision_id', '?')}: empty legal set")
        probs = np.zeros(len(ids), dtype=np.float64)
        probs[legal] = 1.0 / len(legal)
        out.append(
            from_prob_vector(
                probs, ids, mask, latency_ms=latency_ms, candidate_policy="uniform_legal"
            )
        )
    return out


def _ci_bounds(ci: Any) -> tuple[float | None, float | None]:
    """Normalise CI representations to ``(low, high)``."""
    if isinstance(ci, Mapping):
        low = ci.get("low", ci.get("lower", ci.get("ci_low")))
        high = ci.get("high", ci.get("upper", ci.get("ci_high")))
    elif isinstance(ci, (list, tuple, np.ndarray)) and len(ci) >= 2:
        low, high = ci[0], ci[1]
    else:
        low = high = None
    try:
        return (float(low), float(high)) if low is not None and high is not None else (None, None)
    except (TypeError, ValueError):
        return (None, None)


def _test_stale_rate(audit: Mapping[str, Any], split: str = "test") -> float:
    """Read the stale-game rate for the reported split from a validity audit."""
    by_split = audit.get("by_split") or {}
    if isinstance(by_split, Mapping) and split in by_split:
        entry = by_split[split]
        if isinstance(entry, Mapping):
            for key in ("stale_rate", "stale_game_rate"):
                if key in entry:
                    try:
                        return float(entry[key])
                    except (TypeError, ValueError):
                        return 0.0
    try:
        return float(audit.get("stale_game_rate") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _audit_n_games(audit: Mapping[str, Any], fallback: int) -> int:
    try:
        return int(audit.get("n_games") or fallback)
    except (TypeError, ValueError):
        return fallback


def _validity_sensitivity(
    cfg: Mapping[str, Any],
    policy: Any,
    baseline_top3: Any,
    *,
    synthetic: bool,
    sample: int | None,
    n_boot: int,
    seed: int,
    n_games_cleaned: int,
    clean_train: Sequence[Any],
    clean_val: Sequence[Any],
    clean_tasks: Sequence[Any],
    warnings: list[str],
) -> dict[str, Any]:
    """Refit A01 on the unfiltered corpus and score the SAME clean test tasks.

    The 2026-10 test games are themselves clean under tier_b, so re-scoring them
    with the clean-fitted policy would always give an identical number and would
    miss the real threat: *training* on decisions whose heroes were later
    reworked.  Here the only difference between the two arms is the training
    corpus; the held-out decisions are identical, so the paired delta isolates
    training-data contamination.
    """
    dirty_cfg = dict(cfg)
    dirty_cfg["validity"] = "unfiltered"
    dirty_bundle = _build_bundle(dirty_cfg, synthetic=synthetic, sample=sample)
    warnings.extend(f"unfiltered sensitivity: {w}" for w in getattr(dirty_bundle, "warnings", []))
    dirty_train = list(getattr(dirty_bundle, "train", []))[: int(cfg["max_train_tasks"])]
    dirty_val = list(getattr(dirty_bundle, "val", []))
    if not dirty_train or not clean_tasks:
        raise RuntimeError("validity sensitivity needs both dirty train and clean test tasks")
    fresh = _instantiate(type(policy), cfg.get("hyperparams") or {}, seed)
    fresh.fit(dirty_train, dirty_val)
    predictions = [fresh.predict(task) for task in clean_tasks]
    evaluation = lazy_import("research.evaluation")
    if evaluation is None:
        raise RuntimeError("research.evaluation is unavailable for sensitivity arm")
    metrics = call_supported(
        evaluation.evaluate_policy,
        predictions=predictions,
        tasks=clean_tasks,
        candidate_policy=FULL_LEGAL_POOL,
        n_boot=min(n_boot, 100),
        seed=seed,
    )
    dirty_top3 = metrics.get("top3")
    dirty_audit = getattr(dirty_bundle, "validity_audit", None) or {}
    delta: Any = "—"
    try:
        delta = round(float(dirty_top3) - float(baseline_top3), 4)
    except (TypeError, ValueError):
        pass
    interpretation = (
        "Same A01 algorithm and hyperparams, same held-out 2026-10 decisions; only the "
        "TRAINING corpus differs (rework_tier_b vs unfiltered). A non-zero delta is a "
        "data-validity effect from stale-hero training decisions, not an algorithm effect. "
        "The cleaned number is the V1 headline; unfiltered is sensitivity only."
    )
    return {
        "cleaned_validity": cfg.get("validity"),
        "sensitivity_validity": "unfiltered",
        "evaluation_split": "same held-out 2026-10 decisions for both arms",
        "changed_side": "training corpus only",
        "cleaned_top3": baseline_top3,
        "unfiltered_top3": dirty_top3,
        "delta_unfiltered_minus_cleaned": delta,
        "n_games_cleaned": n_games_cleaned,
        "n_games_unfiltered": _audit_n_games(
            dirty_audit, len(getattr(dirty_bundle, "test", []))
        ),
        "n_train_clean": len(clean_train),
        "n_train_unfiltered": len(dirty_train),
        "n_val_clean": len(clean_val),
        "n_decisions_evaluated": len(clean_tasks),
        "interpretation": interpretation,
        "warnings": [str(w) for w in getattr(dirty_bundle, "warnings", [])],
    }


def classify_verdict(
    status: str,
    comparison: Mapping[str, Any],
    audit: Mapping[str, Any],
    *,
    available: bool = True,
) -> str:
    """Map paired evidence to one of the five documented verdict labels."""
    if status == "unavailable" or not available:
        return "pending_reproduction"
    if status != "ok":
        return "invalid"
    if audit.get("verdict") not in (None, "pass"):
        return "invalid"
    n_clusters = int(comparison.get("n_clusters") or 0)
    if n_clusters < MIN_CLUSTERS:
        return "insufficient_evidence"
    lo, hi = _ci_bounds(comparison.get("ci"))
    delta = float(comparison.get("delta") or 0.0)
    excludes = comparison.get("ci_excludes_zero")
    if excludes is None:
        excludes = bool(lo is not None and hi is not None and (lo > 0.0 or hi < 0.0))
    if not excludes:
        return "no_gain"
    if delta > 0.0:
        return "supports_improvement"
    return "no_gain"


def _instantiate(cls: Any, hyperparams: Mapping[str, Any], seed: int) -> Any:
    """Instantiate a method with documented hyperparams plus the global seed."""
    hp = dict(hyperparams)
    hp.setdefault("seed", seed)
    attempts = (hp, {k: v for k, v in hp.items() if k != "seed"}, {"seed": seed}, {})
    last: Exception | None = None
    for kwargs in attempts:
        try:
            return cls(**kwargs)
        except TypeError as exc:
            last = exc
    raise last or TypeError(f"cannot instantiate {cls}")


def _build_bundle(cfg: Mapping[str, Any], *, synthetic: bool, sample: int | None) -> Any:
    benchmarks = lazy_import("research.benchmarks")
    builder = getattr(benchmarks, "build_benchmark", None)
    if builder is None:
        raise RuntimeError("research.benchmarks.build_benchmark is unavailable")
    return call_supported(
        builder,
        dataset_version=cfg["dataset_version"],
        split_version=cfg["split_version"],
        ruleset=cfg["ruleset"],
        split="test",
        as_of_date=str(cfg.get("as_of_date", "2026-10-31")),
        sample_limit=sample,
        seed=int(cfg["seed"]),
        synthetic=synthetic,
        n_decisions=sample or 120,
        candidate_policy=cfg["candidate_policy"],
        validity=cfg.get("validity", "rework_tier_b"),
        games_path=cfg.get("games_path"),
        meta_rate_mode=cfg.get("meta_rate_mode", "full_corpus"),
        split_windows=cfg.get("split_windows"),
        eval_games_path=cfg.get("eval_games_path"),
        rolling_origin=str(cfg.get("rolling_origin", "FINAL")),
        blind_test=bool(cfg.get("blind_test", False)),
    )


def _window_scope(bundle: Any) -> Any:
    """Install the bundle's custom windows while an audit is running.

    ``audit_leakage`` reads the shared ``DEFAULT_SPLIT_WINDOWS`` object; without
    this scope a rolling-origin task would be judged against V2 dates and fail.
    Missing modules (test stubs) degrade to a no-op, never a fabricated pass.
    """
    windows = getattr(bundle, "split_windows", None) or {}
    if not windows:
        return nullcontext()
    try:
        from research.benchmarks.coach_prediction.benchmark import split_windows_scope
    except Exception:  # noqa: BLE001 - audit still runs with the recorded windows
        return nullcontext()
    return split_windows_scope(windows)


def _load_policy(cfg: Mapping[str, Any], key: str, seed: int) -> Any:
    """Build the policy; A06 may legitimately be unwireable in this checkout."""
    if key == "A06":
        module = lazy_import("research.baselines") or lazy_import("research.baselines.v29np")
        cls = getattr(module, "V29NPPolicy", None) if module is not None else None
        if cls is None:
            raise _RunnerStop(
                "unavailable",
                "pending_reproduction",
                "V29NPPolicy is not installed in this checkout; deployed reference arm unwired",
            )
        hp = dict(cfg.get("hyperparams") or {})
        kwargs = {
            "ckpt_dir": Path(str(hp.get("checkpoint") or hp.get("ckpt_dir") or "runs")),
            "device": str(hp.get("device", "cpu")),
        }
        try:
            policy = call_supported(cls, **kwargs)
        except Exception as exc:  # noqa: BLE001 - baseline adapter uses RuntimeError subclass
            name = type(exc).__name__
            raise _RunnerStop(
                "unavailable", "pending_reproduction", f"V29NPPolicy unavailable: {name}: {exc}"
            ) from exc
        return policy

    methods = lazy_import("research.methods")
    mapping = getattr(methods, "METHODS", {}) if methods is not None else {}
    cls = mapping.get(key)
    if cls is None:
        raise RuntimeError(f"method {key} is not registered in research.methods.METHODS")
    return _instantiate(cls, cfg.get("hyperparams") or {}, seed)


def _baseline_predictions(
    cfg: Mapping[str, Any],
    tasks: Sequence[Any],
    out_dir: Path,
    *,
    warnings: list[str],
) -> tuple[list[Prediction], str]:
    """Return paired baseline predictions without fitting on evaluation tasks.

    ``uniform_legal`` is an explicitly declared reference arm.  A01 is a fitted
    baseline, so it must come from predictions produced by a separate A01 run
    on these exact held-out decisions.  Missing, stale, corrupt, or differently
    configured archives fail as unavailable; they never become a fresh fit or a
    uniform stand-in.
    """
    baseline = str(cfg["baseline"])
    if baseline == "uniform_legal":
        return _uniform_predictions(tasks), "uniform_legal (constructed in runner)"
    if short_key(baseline) != "A01":
        raise ValueError(f"unsupported baseline {baseline!r}; expected A01 or uniform_legal")

    declared = str(cfg.get("a01_predictions_path") or "")
    archive = Path(declared) if declared else out_dir / "BP-A-REC-001" / "predictions.parquet"
    if not archive.is_file():
        _baseline_unavailable(
            cfg,
            tasks,
            f"archived predictions file does not exist ({archive})",
        )
    try:
        frame = pd.read_parquet(archive)
        _validate_archived_a01(frame, tasks)
        by_id = {
            row.decision_id: Prediction(
                candidate_ids=tuple(int(x) for x in row.candidate_ids),
                scores=tuple(float(x) for x in row.scores),
                ranking=tuple(int(x) for x in row.ranking),
                latency_ms=float(getattr(row, "latency_ms", 0.0)),
                candidate_policy=str(row.candidate_policy),
                score_kind=str(getattr(row, "score_kind", "prob")),
            )
            for row in frame.itertuples(index=False)
        }
    except Exception as exc:  # noqa: BLE001 - all archive failures are unavailable
        _baseline_unavailable(cfg, tasks, f"archive is unusable ({type(exc).__name__}: {exc})")
    return [by_id[t.decision_id] for t in tasks], f"archived A01 predictions ({archive})"


def _write_artifacts(
    record_dir: Path,
    cfg: Mapping[str, Any],
    record: Mapping[str, Any],
    predictions: Sequence[Prediction],
    tasks: Sequence[Any],
    policy: Any,
) -> None:
    """Write the five archived files; nothing else lives in this directory."""
    record_dir.mkdir(parents=True, exist_ok=True)
    (record_dir / "config.yaml").write_text(
        yaml.safe_dump(dict(cfg), sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    (record_dir / "metrics.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    rows = []
    for task, pred in zip(tasks, predictions):
        rows.append(
            {
                "decision_id": getattr(task, "decision_id", ""),
                "series_id": getattr(task, "series_id", ""),
                "phase": getattr(task, "phase", ""),
                "expert_index": int(getattr(task, "expert_index", -1)),
                "candidate_ids": [int(x) for x in pred.candidate_ids],
                "scores": [float(x) for x in pred.scores],
                "ranking": [int(x) for x in pred.ranking],
                "latency_ms": float(pred.latency_ms),
                "candidate_policy": pred.candidate_policy,
                "score_kind": pred.score_kind,
            }
        )
    frame = pd.DataFrame(
        rows,
        columns=[
            "decision_id", "series_id", "phase", "expert_index", "candidate_ids",
            "scores", "ranking", "latency_ms", "candidate_policy", "score_kind",
        ],
    )
    frame.to_parquet(record_dir / "predictions.parquet", index=False)

    metadata = {
        "experiment_id": cfg["experiment_id"],
        "algorithm": cfg["algorithm"],
        "policy_name": getattr(policy, "name", "unknown") if policy is not None else "unknown",
        "policy_family": getattr(policy, "family", "unknown") if policy is not None else "unknown",
        "hyperparams": dict(cfg.get("hyperparams") or {}),
        "candidate_policy": record.get("candidate_policy", cfg["candidate_policy"]),
        "validity": record.get("validity", ""),
        "games_path": record.get("games_path", ""),
        "validity_audit": record.get("validity_audit", {}),
        "meta_rate_mode": record.get("meta_rate_mode", "full_corpus"),
        "version_audit": record.get("version_audit", {}),
        "git_commit": record.get("git_commit", ""),
        "git_provenance": dict(record.get("git_provenance") or {}),
        "n_games_dropped": record.get("n_games_dropped", 0),
        "n_train": record.get("n_train", 0),
        "n_val": record.get("n_val", 0),
        "n_test": record.get("n_test", 0),
        "seed": record.get("seed"),
        "rolling_origin": record.get("rolling_origin", "FINAL"),
        "seeds_planned": list(record.get("seeds_planned") or []),
        "eval_games_path": record.get("eval_games_path", ""),
        "corpus_provenance": dict(record.get("corpus_provenance") or {}),
        "split_windows": dict(record.get("split_windows") or {}),
        "blind_test": bool(record.get("blind_test", False)),
        "max_train_tasks": record.get("max_train_tasks"),
        "model_persisted": False,
        "persistence_note": "V1 archives predictions and metadata; weights are not archived",
    }
    (record_dir / "model_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    (record_dir / "comparison.md").write_text(_comparison_markdown(record), encoding="utf-8")


def _comparison_markdown(record: Mapping[str, Any]) -> str:
    comparison = record.get("comparison") or {}
    ci = _ci_bounds(comparison.get("ci"))
    ci_text = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if None not in ci else "—"
    warnings = record.get("warnings") or []
    lines = [
        f"# Experiment {record.get('experiment_id', '?')} — {record.get('algorithm', '?')}",
        "",
        f"- **Verdict:** `{record.get('verdict', '?')}`",
        f"- **Status:** `{record.get('status', '?')}`",
        f"- **Primary metric:** {record.get('primary_metric', '?')}",
        f"- **Baseline:** {record.get('baseline', '?')} "
        f"(source: {record.get('baseline_source', '—')})",
        f"- **Paired delta:** {comparison.get('delta', '—')} "
        f"CI {ci_text}, clusters={comparison.get('n_clusters', '—')}",
        f"- **Sign test:** {comparison.get('sign_test', '—')}",
        "",
        "## DATA vs RESULTS separated",
        "",
        (
            f"- CODE: commit `{record.get('git_commit') or '—'}`, "
            f"dirty worktree `{record.get('git_provenance', {}).get('dirty_worktree', 'unknown')}`, "
            f"source hash `{record.get('git_provenance', {}).get('source_hash') or '—'}`."
        ),
        f"- DATA: dataset `{record.get('dataset_version')}`, "
        f"split `{record.get('split_version')}`, "
        f"ruleset `{record.get('ruleset')}`, validity `{record.get('validity')}`, "
        f"candidate pool `{record.get('candidate_policy')}`, "
        f"synthetic={record.get('synthetic')}, cutoff `{record.get('data_cutoff', '—')}`.",
        f"- PROTOCOL: origin `{record.get('rolling_origin', 'FINAL')}`, "
        f"seed `{record.get('seed', '—')}`, "
        f"seeds_planned `{record.get('seeds_planned') or [record.get('seed')]}`, "
        f"max_train_tasks `{record.get('max_train_tasks', '—')}`, "
        f"blind_test `{record.get('blind_test', False)}`, "
        f"eval corpus `{record.get('eval_games_path') or '—'}`.",
        f"- CORPUS: `{record.get('games_path', '—')}`, "
        f"games dropped by validity filter: {record.get('n_games_dropped', '—')}, "
        f"meta rates `{record.get('meta_rate_mode', 'full_corpus')}`, "
        f"version audit stale slots "
        f"{record.get('version_audit', {}).get('n_stale_major_slots', '—')}.",
        f"- CORPUS PROVENANCE: "
        f"{record.get('corpus_provenance') or {'train_val': record.get('games_path', '—')}}.",
        f"- RESULTS: top3 `{record.get('top3', '—')}`, NLL `{record.get('nll', '—')}`, "
        f"coverage `{record.get('candidate_coverage', '—')}`. "
        "Absolute values are only comparable inside this protocol.",
        "",
        "## Caveats",
        "",
    ]
    lines.extend(f"- {w}" for w in warnings) if warnings else lines.append("- None recorded.")
    if record.get("caveat"):
        lines.extend(["", f"**Verdict caveat:** {record['caveat']}"])
    sensitivity = record.get("data_validity_sensitivity") or {}
    if sensitivity:
        lines.extend(
            [
                "",
                "## Data-validity sensitivity (A01 only)",
                "",
                f"- cleaned `{sensitivity.get('cleaned_validity')}` top3: "
                f"{sensitivity.get('cleaned_top3', '—')}",
                f"- unfiltered top3: {sensitivity.get('unfiltered_top3', '—')} "
                f"(delta {sensitivity.get('delta_unfiltered_minus_cleaned', '—')})",
                f"- {sensitivity.get('interpretation', '')}",
            ]
        )
    if record.get("failure_reason"):
        lines.extend(["", f"**Failure reason:** {record['failure_reason']}"])
    return "\n".join(lines) + "\n"


def run_experiment(
    cfg: Mapping[str, Any] | str,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    synthetic: bool = False,
    sample: int | None = None,
    registry: ExperimentRegistry | None = None,
    n_boot: int = 500,
    record_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one experiment and archive its five files.

    ``cfg`` may be a resolved config mapping or an experiment key (e.g. ``"A01"``).
    ``sample`` limits the built benchmark; in synthetic mode it becomes
    ``n_decisions``.  Failures are archived as records, never raised to the CLI.
    ``record_dir`` redirects the five files (multi-seed archives); the default
    ``<out_dir>/<experiment_id>`` layout is unchanged for single runs.
    """
    reg = registry or ExperimentRegistry()
    if isinstance(cfg, str):
        cfg = reg.get(cfg)
    cfg = dict(cfg)
    seed = int(cfg.get("seed", 42))
    key = str(cfg.get("experiment_key") or short_key(str(cfg.get("experiment_id", ""))))
    out_dir = Path(out_dir)
    archive_dir = (
        Path(record_dir)
        if record_dir is not None
        else out_dir / str(cfg.get("experiment_id", key or "unknown"))
    )
    started = time.perf_counter()
    created_at = datetime.now(timezone.utc).isoformat()

    record: dict[str, Any] = {
        "experiment_id": cfg.get("experiment_id"),
        "experiment_key": key,
        "task": cfg.get("task"),
        "algorithm": cfg.get("algorithm"),
        "dataset_version": cfg.get("dataset_version"),
        "split_version": cfg.get("split_version"),
        "ruleset": cfg.get("ruleset"),
        "validity": cfg.get("validity", "rework_tier_b"),
        "games_path": "",
        "validity_audit": {},
        "meta_rate_mode": cfg.get("meta_rate_mode", "full_corpus"),
        "version_audit": {},
        "n_games_dropped": 0,
        "caveat": "",
        "data_validity_sensitivity": {},
        "candidate_policy": cfg.get("candidate_policy"),
        "seed": seed,
        "primary_metric": cfg.get("primary_metric"),
        "baseline": cfg.get("baseline"),
        "max_train_tasks": cfg.get("max_train_tasks"),
        "hyperparams": dict(cfg.get("hyperparams") or {}),
        "synthetic": bool(synthetic),
        "sample": sample,
        "n_boot": n_boot,
        "rolling_origin": str(cfg.get("rolling_origin", "FINAL")),
        "seeds_planned": [int(s) for s in (cfg.get("seeds_planned") or [])],
        "eval_games_path": str(cfg.get("eval_games_path") or ""),
        "corpus_provenance": {},
        "split_windows": {
            str(name): tuple(window)
            for name, window in (cfg.get("split_windows") or {}).items()
        },
        "blind_test": bool(cfg.get("blind_test", False)),
        "as_of_date": str(cfg.get("as_of_date", "2026-10-31")),
        "research_lab_version": RESEARCH_LAB_VERSION,
        "git_provenance": _git_provenance(),
        "git_commit": _git_commit(),
        "created_at": created_at,
        "status": "ok",
        "verdict": "insufficient_evidence",
        "failure_reason": "",
        "warnings": [],
        "n_train": 0,
        "n_val": 0,
        "n_test": 0,
        "evaluation": {},
        "comparison": {},
        "calibration": {},
        "leakage_audit": {},
    }
    warnings: list[str] = record["warnings"]
    policy: Any = None
    predictions: list[Prediction] = []
    tasks: list[Any] = []

    try:
        pf = preflight(
            cfg,
            synthetic=synthetic,
            origin=str(cfg.get("rolling_origin", "FINAL")),
            blind_test=bool(cfg.get("blind_test", False)),
        )
        warnings.extend(pf.warnings)
        if not pf.ok:
            raise _RunnerStop("invalid", "invalid", "preflight: " + "; ".join(pf.errors))

        bundle = _build_bundle(cfg, synthetic=synthetic, sample=sample)
        train = list(getattr(bundle, "train", []))[: int(cfg["max_train_tasks"])]
        val = list(getattr(bundle, "val", []))
        tasks = list(getattr(bundle, "test", []))
        if not tasks:
            raise _RunnerStop("invalid", "invalid", "benchmark produced no test decisions")
        record["n_train"], record["n_val"], record["n_test"] = len(train), len(val), len(tasks)
        bundle_warnings = [str(w) for w in getattr(bundle, "warnings", [])]
        warnings.extend(bundle_warnings)
        record["data_cutoff"] = str(getattr(bundle, "data_cutoff", ""))
        record["validity"] = str(getattr(bundle, "validity", cfg.get("validity")))
        record["games_path"] = str(getattr(bundle, "games_path", "") or "")
        record["n_games_dropped"] = int(getattr(bundle, "n_games_dropped", 0) or 0)
        record["meta_rate_mode"] = str(getattr(bundle, "meta_rate_mode", cfg.get("meta_rate_mode")))
        record["version_audit"] = dict(getattr(bundle, "version_audit", {}) or {})
        record["rolling_origin"] = str(getattr(bundle, "rolling_origin", "FINAL"))
        record["eval_games_path"] = str(getattr(bundle, "eval_games_path", "") or "")
        record["corpus_provenance"] = dict(getattr(bundle, "corpus_provenance", {}) or {})
        record["split_windows"] = {
            str(name): tuple(window)
            for name, window in (getattr(bundle, "split_windows", {}) or {}).items()
        }
        bundle_audit = getattr(bundle, "validity_audit", None)
        if bundle_audit is not None:
            record["validity_audit"] = dict(bundle_audit)

        with _window_scope(bundle):
            pf = preflight(
                cfg,
                tasks=train + val + tasks,
                validity_audit=record["validity_audit"] or None,
                synthetic=synthetic,
                origin=str(cfg.get("rolling_origin", "FINAL")),
                blind_test=bool(cfg.get("blind_test", False)),
            )
        warnings.extend(w for w in pf.warnings if w not in warnings)
        if not pf.ok:
            raise _RunnerStop("invalid", "invalid", "preflight(audit): " + "; ".join(pf.errors))

        policy = _load_policy(cfg, key, seed)
        policy.fit(train, val)
        predictions = []
        for task in tasks:
            try:
                predictions.append(policy.predict(task))
            except Exception as exc:  # noqa: BLE001 - baseline may fail per-task
                if type(exc).__name__ == "BaselineUnavailable":
                    raise _RunnerStop(
                        "unavailable", "pending_reproduction", f"v29np predict failed: {exc}"
                    ) from exc
                raise

        evaluation = lazy_import("research.evaluation")
        if evaluation is None:
            raise RuntimeError("research.evaluation is unavailable")
        eval_metrics = call_supported(
            evaluation.evaluate_policy,
            predictions=predictions,
            tasks=tasks,
            candidate_policy=FULL_LEGAL_POOL,
            n_boot=n_boot,
            seed=seed,
        )
        record["evaluation"] = dict(eval_metrics)
        record.update({k: v for k, v in eval_metrics.items() if k != "warnings"})
        warnings.extend(str(w) for w in eval_metrics.get("warnings", []))

        baseline_preds, baseline_source = _baseline_predictions(
            cfg, tasks, out_dir, warnings=warnings
        )
        record["baseline_source"] = baseline_source
        comparison = call_supported(
            evaluation.paired_compare,
            preds_a=predictions,
            preds_b=baseline_preds,
            tasks=tasks,
            metric=cfg["primary_metric"],
            n_boot=n_boot,
            seed=seed,
        )
        record["comparison"] = dict(comparison)
        warnings.extend(str(w) for w in comparison.get("warnings", []))

        calibration = call_supported(
            evaluation.calibration_report, predictions=predictions, tasks=tasks, n_bins=10
        )
        record["calibration"] = dict(calibration)

        with _window_scope(bundle):
            audit = call_supported(
                evaluation.audit_leakage,
                tasks=train + val + tasks,
                validity_audit=record["validity_audit"] or None,
            )
        record["leakage_audit"] = dict(audit)
        if audit.get("verdict") not in (None, "pass"):
            warnings.append("leakage audit failed; verdict forced to invalid")

        verdict = classify_verdict(record["status"], comparison, audit, available=True)
        validity_audit = record["validity_audit"] or {}
        reported_split = str(getattr(bundle, "split", "test"))
        stale_rate = _test_stale_rate(validity_audit, split=reported_split)
        if stale_rate > 0.0:
            warnings.append(
                f"stale_game_rate={stale_rate:.4f} on reported split {reported_split!r}; "
                "verdict forced to invalid"
            )
            verdict = "invalid"
        leak_declared = bool(
            validity_audit.get("meta_rate_asof_leak") or audit.get("meta_rate_asof_leak")
        )
        if leak_declared:
            record["caveat"] = (
                "Validity audit declares meta_rate_asof_leak=True: heroes.parquet pick/ban "
                "rates span the whole corpus. Any positive result is at most "
                "supports_improvement, never a verified win; verification needs a lagged "
                "meta-rate table."
            )
            warnings.append("meta_rate_asof_leak declared; positive claims carry a caveat")
        record["verdict"] = verdict

        if key == "A01" and record["status"] == "ok":
            if record["eval_games_path"] or str(cfg.get("rolling_origin", "FINAL")) != "FINAL":
                reason = (
                    "dual-corpus or rolling origin: the same clean 2026-10 test tasks "
                    "that the A01 unfiltered refit assumes do not hold"
                )
                warnings.append(f"data-validity sensitivity skipped: {reason}")
                record["data_validity_sensitivity"] = {"status": "skipped", "reason": reason}
            else:
                try:
                    sensitivity_cfg = dict(cfg)
                    sensitivity_cfg["validity"] = cfg.get("validity", "rework_tier_b")
                    record["data_validity_sensitivity"] = _validity_sensitivity(
                        sensitivity_cfg,
                        policy,
                        record.get("top3"),
                        synthetic=synthetic,
                        sample=sample,
                        n_boot=n_boot,
                        seed=seed,
                        n_games_cleaned=_audit_n_games(
                            validity_audit, record.get("n_test", len(tasks))
                        ),
                        clean_train=train,
                        clean_val=val,
                        clean_tasks=tasks,
                        warnings=warnings,
                    )
                except Exception as exc:  # noqa: BLE001 - never break the main run
                    warnings.append(
                        f"data-validity sensitivity arm failed: {type(exc).__name__}: {exc}"
                    )
    except _RunnerStop as stop:
        record["status"] = stop.status
        record["verdict"] = stop.verdict
        record["failure_reason"] = stop.reason
    except Exception as exc:  # noqa: BLE001 - every failure becomes an archived record
        record["status"] = "invalid"
        record["verdict"] = "invalid"
        record["failure_reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        record["runtime_seconds"] = round(time.perf_counter() - started, 4)
        if not predictions:
            # Keep the five-file contract even for a failed/unavailable run.
            try:
                predictions = _uniform_predictions(tasks) if tasks else []
            except Exception:  # noqa: BLE001 - defensive smoke-test guard
                predictions = []
        _write_artifacts(archive_dir, cfg, record, predictions, tasks, policy)
    return record


def _stat_block(values: Sequence[Any]) -> dict[str, Any]:
    """Mean / sd / min / max for a numeric series; ``None`` for no observations.

    ``sd`` uses the sample estimator (``ddof=1``) for >= 2 seeds so a two-seed
    smoke run does not claim zero variance by construction.  Missing values are
    skipped, never imputed with zero: an unrun model stays absent from summary.
    """
    numbers = []
    for value in values:
        try:
            if isinstance(value, bool) or value is None:
                continue
            numbers.append(float(value))
        except (TypeError, ValueError):
            continue
    if not numbers:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    array = np.asarray(numbers, dtype=np.float64)
    return {
        "n": int(array.size),
        "mean": float(np.mean(array)),
        "sd": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def multi_seed_summary(
    records: Sequence[Mapping[str, Any]],
    *,
    metric: str = "top3",
    seeds_planned: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Aggregate per-seed archives without inventing numbers for failed seeds.

    The paired delta / CI against A01 is summarised *per seed* (the bootstrap
    is seed-specific), with a cross-seed mean of the CI bounds reported as a
    descriptive convenience.  Only records with A01 as their declared baseline
    contribute to the paired block.
    """
    per_seed: list[dict[str, Any]] = []
    deltas: list[Any] = []
    ci_lows: list[Any] = []
    ci_highs: list[Any] = []
    for record in records:
        comparison = record.get("comparison") or {}
        is_mapping = isinstance(comparison, Mapping)
        low, high = _ci_bounds(comparison.get("ci")) if is_mapping else (None, None)
        paired = str(record.get("baseline", "")).upper().startswith("A01")
        delta = comparison.get("delta") if (is_mapping and paired) else None
        if delta is not None:
            deltas.append(delta)
            if low is not None and high is not None:
                ci_lows.append(low)
                ci_highs.append(high)
        per_seed.append(
            {
                "seed": record.get("seed"),
                "status": record.get("status"),
                "verdict": record.get("verdict"),
                "top3": record.get("top3"),
                "n_clusters": comparison.get("n_clusters") if is_mapping else None,
                "delta_vs_a01": delta,
                "ci_vs_a01": [low, high] if low is not None and high is not None else None,
                "ci_excludes_zero": comparison.get("ci_excludes_zero") if is_mapping else None,
                "runtime_seconds": record.get("runtime_seconds"),
            }
        )
    first = dict(records[0]) if records else {}
    return {
        "experiment_id": first.get("experiment_id"),
        "experiment_key": first.get("experiment_key"),
        "metric": metric,
        "seeds": [record.get("seed") for record in records],
        "seeds_planned": list(seeds_planned or [r.get("seed") for r in records]),
        "n_seeds": int(len(records)),
        "protocol": {
            "rolling_origin": first.get("rolling_origin", "FINAL"),
            "eval_games_path": first.get("eval_games_path", ""),
            "max_train_tasks": first.get("max_train_tasks"),
            "synthetic": first.get("synthetic", False),
            "sample": first.get("sample"),
            "n_boot": first.get("n_boot"),
            "split_windows": {
                str(name): [str(bound) if bound is not None else None for bound in window]
                for name, window in (first.get("split_windows") or {}).items()
            },
        },
        "values": {metric: _stat_block([r.get(metric) for r in records])},
        "paired_vs_a01": {
            "delta": _stat_block(deltas),
            "ci_low_mean": _stat_block(ci_lows).get("mean"),
            "ci_high_mean": _stat_block(ci_highs).get("mean"),
            "n_seeds_with_ci": int(len(ci_lows)),
            "note": (
                "CI bounds are per-seed clustered bootstraps; the mean of bounds is "
                "descriptive, not a combined 95% interval."
            ),
        },
        "per_seed": per_seed,
        "verdict_counts": {
            str(verdict): sum(1 for r in records if r.get("verdict") == verdict)
            for verdict in sorted({str(r.get("verdict")) for r in records})
        },
    }


def run_multi_seed(
    cfg: Mapping[str, Any] | str,
    seeds: Sequence[int],
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    synthetic: bool = False,
    sample: int | None = None,
    registry: ExperimentRegistry | None = None,
    n_boot: int = 500,
) -> dict[str, Any]:
    """Run one experiment for each seed into ``<eid>/seed_<N>/`` archives.

    A06 is skipped with an explicit note: a missing deployed checkpoint yields
    ``pending_reproduction`` regardless of seed, so repeating it buys nothing.
    Existing flat V1/V2 archives are never overwritten.
    """
    reg = registry or ExperimentRegistry()
    resolved = dict(reg.get(cfg) if isinstance(cfg, str) else cfg)
    ordered_seeds: list[int] = []
    for seed in seeds:
        value = int(seed)
        if value not in ordered_seeds:
            ordered_seeds.append(value)
    if not ordered_seeds:
        raise ValueError("at least one seed is required")
    key = str(resolved.get("experiment_key") or short_key(str(resolved.get("experiment_id", ""))))
    eid = str(resolved.get("experiment_id", key or "unknown"))
    experiment_dir = Path(out_dir) / eid
    resolved["seeds_planned"] = list(ordered_seeds)

    if key == "A06":
        result = {
            "experiment_id": eid,
            "experiment_key": key,
            "status": "skipped",
            "reason": (
                "A06 v29np adapter is unwired; pending_reproduction is seed-independent. "
                "Run a single seed to record the unavailable arm."
            ),
            "seeds": ordered_seeds,
        }
        experiment_dir.mkdir(parents=True, exist_ok=True)
        (experiment_dir / "multi_seed_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        return result

    records: list[dict[str, Any]] = []
    for seed in ordered_seeds:
        per_seed_cfg = dict(resolved)
        per_seed_cfg["seed"] = seed
        if key != "A01":
            a01 = Path(out_dir) / "BP-A-REC-001" / f"seed_{seed}" / "predictions.parquet"
            if a01.exists():
                per_seed_cfg["a01_predictions_path"] = str(a01)
        record = run_experiment(
            per_seed_cfg,
            out_dir=out_dir,
            synthetic=synthetic,
            sample=sample,
            registry=reg,
            n_boot=n_boot,
            record_dir=experiment_dir / f"seed_{seed}",
        )
        records.append(record)

    summary = multi_seed_summary(
        records,
        metric=str(resolved.get("primary_metric", "top3")),
        seeds_planned=ordered_seeds,
    )
    experiment_dir.mkdir(parents=True, exist_ok=True)
    (experiment_dir / "multi_seed_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return summary
