"""Preflight checks that run before any expensive fit.

A failed preflight is **never** silently skipped: the runner records an
``invalid`` verdict with the blocking reasons.  The function returns a
:class:`PreflightResult` carrying both blocking errors and non-blocking warnings
(it also behaves like a dict for callers that prefer ``result["errors"]``).
"""

from __future__ import annotations

import inspect
import math
import re
import sys
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from research.experiments.registry import ALGORITHM_TO_KEY, ID_TO_KEY, REQUIRED_KEYS, short_key

#: Fallbacks used only when research.benchmarks has not landed in this checkout.
FALLBACK_DATASET_VERSION = "bp_dataset_v1"
FALLBACK_SPLIT_VERSION = "forward_v1"
FALLBACK_RULESETS = ("kpl_global_bp", "training_room_bp", "ranked_bp")
FALLBACK_VALIDITY = (
    "unfiltered", "rework_tier_b", "rework_tier_a", "hero_mask_tier_b", "soft_tier_b",
)
FALLBACK_GAME_LEVEL = ("unfiltered", "rework_tier_b", "rework_tier_a")
FALLBACK_ORIGINS = ("R1", "R2", "R3", "FINAL")
BLIND_ORIGIN = "NOV_BLIND"
NOV_BLIND_AS_OF = "2026-11-30"
SUPPORTED_METRICS = frozenset({"top1", "top3", "top5", "nll", "brier", "ece"})
_TOP_K_PATTERN = re.compile(r"^top\d+_prior$")


def _ensure_project_src() -> None:
    """Make the sibling ``src/`` layout importable for ``python -m research.cli``.

    The checkout is not pip-installed in-place, so ``kplbp`` is otherwise only
    visible to pytest (via ``tests/conftest.py``).  This bootstrap lives in the
    lab layer and never modifies any project file.
    """
    try:
        import_module("kplbp")
    except ImportError:
        src = Path(__file__).resolve().parents[2] / "src"
        if src.is_dir() and str(src) not in sys.path:
            sys.path.insert(0, str(src))


def lazy_import(dotted: str) -> Any:
    """Import ``dotted`` or return ``None``; never raises on a missing module."""
    _ensure_project_src()
    try:
        module = import_module(dotted)
    except Exception:  # pragma: no cover - depends on parallel agents landing
        return None
    return module


def call_supported(fn: Callable[..., Any], **kwargs: Any) -> Any:
    """Call ``fn`` with only the keyword arguments its signature accepts.

    Parallel agents own the benchmark/evaluation modules; this adapter keeps the
    lab compatible with small signature changes while still passing every
    argument we know about.  Unexpected kwargs are dropped with no side effects.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return fn(**kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**kwargs)
    accepted = {name: value for name, value in kwargs.items() if name in params}
    return fn(**accepted)


@dataclass(frozen=True)
class PreflightResult:
    """Outcome of :func:`preflight`."""

    ok: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    checks: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok

    def __getitem__(self, key: str) -> Any:
        data = self.as_dict()
        if key not in data:
            raise KeyError(key)
        return data[key]

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.errors)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "checks": dict(self.checks),
        }


def _validity_constants() -> tuple[tuple[str, ...], tuple[str, ...]]:
    module = lazy_import("research.datasets.validity")
    if module is None:
        return FALLBACK_VALIDITY, FALLBACK_GAME_LEVEL
    policies = tuple(str(p) for p in getattr(module, "VALIDITY_POLICIES", FALLBACK_VALIDITY))
    game_level = tuple(
        str(p) for p in getattr(module, "GAME_LEVEL_POLICIES", FALLBACK_GAME_LEVEL)
    )
    return policies or FALLBACK_VALIDITY, game_level or FALLBACK_GAME_LEVEL


def _version_constants() -> tuple[str, str, tuple[str, ...]]:
    module = lazy_import("research.benchmarks")
    if module is None:
        return FALLBACK_DATASET_VERSION, FALLBACK_SPLIT_VERSION, FALLBACK_RULESETS
    dataset = str(getattr(module, "DATASET_VERSION", FALLBACK_DATASET_VERSION))
    split = str(getattr(module, "SPLIT_VERSION", FALLBACK_SPLIT_VERSION))
    rulesets = tuple(str(r) for r in getattr(module, "RULESETS", FALLBACK_RULESETS))
    return dataset, split, rulesets or FALLBACK_RULESETS


def _origin_names() -> tuple[str, ...]:
    """Known origin names, with a safe fallback if rolling has not landed."""
    module = lazy_import("research.benchmarks.rolling")
    names = tuple(str(n) for n in getattr(module, "ROLLING_ORIGINS", ())) if module else ()
    return names or FALLBACK_ORIGINS


def _validate_windows(windows: Any) -> list[str]:
    """Local, dependency-free sanity check for a custom split-window mapping."""
    if windows is None:
        return []
    if not isinstance(windows, Mapping):
        return ["split_windows must be a mapping"]
    problems: list[str] = []
    for name in ("train", "val", "test"):
        window = windows.get(name)
        if not isinstance(window, (tuple, list)) or len(window) != 2:
            problems.append(f"split_windows[{name!r}] must be (start, end)")
            continue
        lo, hi = window
        if lo is not None and hi is not None and lo >= hi:
            problems.append(f"split_windows[{name!r}] has start >= end")
    if not problems:
        train, val, test = (windows[n] for n in ("train", "val", "test"))
        if not (train[1] <= val[0] and val[1] <= test[0]):
            problems.append("split_windows must be chronological and non-overlapping")
    return problems


def preflight(
    cfg: Mapping[str, Any],
    *,
    tasks: Sequence[Any] | None = None,
    validity_audit: Mapping[str, Any] | None = None,
    synthetic: bool = False,
    origin: str | None = None,
    blind_test: bool = False,
) -> PreflightResult:
    """Check schema, versions, ruleset isolation, seed and time-split sanity.

    ``tasks`` (when supplied) are handed to ``audit_leakage`` from the evaluation
    package.  If that package is not yet present, a warning is recorded instead
    of pretending the audit passed.  Rolling-origin names, custom windows and
    the blind-test flag are validated here so an invalid formal run is blocked
    before any fit.
    """
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}

    for key in REQUIRED_KEYS:
        if key not in cfg:
            errors.append(f"missing required config key: {key}")
    if errors:
        return PreflightResult(False, tuple(errors), tuple(warnings), checks)

    if cfg["task"] != "coach_prediction":
        errors.append(f"unsupported task: {cfg['task']!r}")

    algorithm = str(cfg["algorithm"]).strip().lower()
    key = short_key(str(cfg["experiment_id"])) or str(cfg.get("experiment_key", ""))
    checks["experiment_key"] = key
    checks["algorithm"] = algorithm
    if algorithm not in ALGORITHM_TO_KEY:
        errors.append(f"unknown algorithm: {algorithm!r}")
    elif key and ALGORITHM_TO_KEY[algorithm] != key:
        errors.append(f"algorithm {algorithm!r} does not match experiment {key}")

    expected_id = ID_TO_KEY.get(key, (str(cfg["experiment_id"]), ""))[0]
    if str(cfg["experiment_id"]) != expected_id:
        errors.append(
            f"experiment_id {cfg['experiment_id']!r} does not match expected {expected_id!r}"
        )

    dataset, split, rulesets = _version_constants()
    checks.update({"dataset_version": dataset, "split_version": split, "rulesets": rulesets})
    if str(cfg["dataset_version"]) != dataset:
        errors.append(f"dataset_version must be {dataset!r}, got {cfg['dataset_version']!r}")
    if str(cfg["split_version"]) != split:
        errors.append(f"split_version must be {split!r}, got {cfg['split_version']!r}")

    ruleset = str(cfg["ruleset"])
    known_rulesets = set(rulesets) | set(FALLBACK_RULESETS)
    if ruleset not in known_rulesets:
        errors.append(f"unknown ruleset: {ruleset!r}")
    if ruleset != "kpl_global_bp":
        errors.append(f"ruleset must be kpl_global_bp in V1; got {ruleset!r}")
    # Guard against a stray second ruleset name smuggled into hyperparams/flags.
    haystack = f"{ruleset} {cfg.get('hyperparams', {})}"
    seen = {r for r in known_rulesets if r in haystack}
    if len(seen) > 1:
        errors.append(f"accidental ruleset mixing detected: {sorted(seen)}")
    checks["ruleset_isolated"] = len(seen) <= 1

    validity = str(cfg["validity"])
    policies, game_level = _validity_constants()
    variants = lazy_import("research.datasets.rework_variants")
    variant_policies = set(getattr(variants, "REWORK_VARIANT_POLICIES", ()))
    adjustment_policies = set(getattr(variants, "TASK_ADJUSTMENT_POLICIES", ()))
    runner_tag = str(getattr(variants, "REWORK_RUNNER_TAG", "rework_runner_v1"))
    checks["validity"] = validity
    if validity not in set(policies) | variant_policies:
        errors.append(
            f"unknown validity policy: {validity!r}; expected one of "
            f"{sorted(set(policies) | variant_policies)}"
        )
    if validity in adjustment_policies:
        checks["task_adjustments_required"] = True
        if str(cfg.get("task_adjustment_support", "")) != runner_tag:
            errors.append(
                f"validity={validity!r} carries per-decision hero masks / sample weights; "
                "the standard V1 runner cannot honour them (silently ignoring them is "
                f"forbidden). Use the rework-aware runner with task_adjustment_support="
                f"{runner_tag!r}."
            )
        else:
            warnings.append(
                f"validity={validity!r} requires per-decision adjustments; the rework-aware "
                "runner must materialise them from the variant sidecars and pass them to fit"
            )
    elif validity not in game_level:
        warnings.append(
            f"validity={validity!r} is not a default game-level policy; corpus provenance "
            "must be recorded explicitly (sensitivity / non-default corpus)"
        )

    meta_rate_mode = str(cfg.get("meta_rate_mode", "full_corpus"))
    checks["meta_rate_mode"] = meta_rate_mode
    if meta_rate_mode not in ("full_corpus", "lagged", "asof_full"):
        errors.append(
            f"unknown meta_rate_mode: {meta_rate_mode!r}; "
            "expected 'full_corpus', 'lagged' or 'asof_full'"
        )
    if meta_rate_mode in ("lagged", "asof_full"):
        warnings.append(
            f"meta_rate_mode={meta_rate_mode}: per-decision as-of rates, "
            "no full-corpus meta leak"
        )

    # -- rolling origin / blind-test axis -------------------------------------
    origin_name = str(origin or cfg.get("rolling_origin") or "FINAL")
    blind = bool(blind_test or cfg.get("blind_test", False))
    known = set(_origin_names()) | {BLIND_ORIGIN}
    checks["rolling_origin"] = origin_name
    checks["blind_test"] = blind
    if origin_name not in known:
        errors.append(f"unknown rolling_origin: {origin_name!r}; expected one of {sorted(known)}")
    if blind and origin_name not in (BLIND_ORIGIN, "FINAL"):
        warnings.append(f"blind_test overrides origin {origin_name!r} with {BLIND_ORIGIN}")
    if blind and synthetic:
        errors.append("blind_test cannot be combined with --synthetic: no eval corpus is held out")
    eval_path = str(cfg.get("eval_games_path") or "")
    if blind:
        checks["eval_games_path"] = eval_path
        if not eval_path:
            errors.append("blind_test requires eval_games_path (e.g. games_with_nov.parquet)")
        elif not Path(eval_path).exists():
            errors.append(f"eval_games_path does not exist: {eval_path}")
        as_of = str(cfg.get("as_of_date") or "")
        if as_of and as_of < NOV_BLIND_AS_OF:
            errors.append(
                f"November blind test requires as_of_date >= {NOV_BLIND_AS_OF}; got {as_of!r}"
            )
    elif eval_path:
        checks["eval_games_path"] = eval_path
        warnings.append("eval_games_path supplied without blind_test; dual-corpus benchmark")
    problems = _validate_windows(cfg.get("split_windows"))
    errors.extend(problems)
    if cfg.get("split_windows") is not None and not problems:
        checks["split_windows"] = dict(cfg["split_windows"])
        warnings.append("custom split_windows: leakage audit uses the override windows")

    candidate_policy = str(cfg["candidate_policy"])
    if candidate_policy != "full_legal_pool" and not _TOP_K_PATTERN.match(candidate_policy):
        errors.append(f"unknown candidate_policy: {candidate_policy!r}")
    if candidate_policy != "full_legal_pool":
        warnings.append(
            "restricted candidate pool: report candidate_coverage and full-pool Top-3 "
            "before comparing with V1 baselines"
        )

    seed = cfg["seed"]
    try:
        seed_value = float(seed)
        finite = math.isfinite(seed_value) and seed_value.is_integer()
    except (TypeError, ValueError):
        finite = False
    if not finite:
        errors.append(f"seed must be a finite integer, got {seed!r}")
    checks["seed_finite"] = finite

    try:
        max_tasks = int(cfg["max_train_tasks"])
        if max_tasks <= 0:
            raise ValueError("non-positive")
    except (TypeError, ValueError):
        errors.append(f"max_train_tasks must be a positive integer, got {cfg['max_train_tasks']!r}")

    if str(cfg["primary_metric"]) not in SUPPORTED_METRICS:
        errors.append(f"unsupported primary_metric: {cfg['primary_metric']!r}")

    baseline = str(cfg["baseline"])
    if key == "A01":
        if baseline != "uniform_legal":
            warnings.append(f"A01 should use uniform_legal as baseline, got {baseline!r}")
    elif short_key(baseline) != "A01":
        errors.append(f"A02-A06 must use A01 as baseline, got {baseline!r}")

    if synthetic:
        warnings.append("synthetic benchmark: pipeline smoke test only, no scientific conclusion")

    # Time-split sanity via the evaluation package's leakage audit.
    if tasks is None:
        warnings.append("audit_leakage deferred: no tasks supplied to preflight")
    else:
        evaluation = lazy_import("research.evaluation")
        audit = getattr(evaluation, "audit_leakage", None) if evaluation is not None else None
        if audit is None:
            warnings.append("audit_leakage unavailable: evaluation module not installed yet")
        else:
            try:
                report = call_supported(
                    audit,
                    tasks=tasks,
                    validity_audit=dict(validity_audit) if validity_audit else None,
                )
                verdict = report.get("verdict") if isinstance(report, Mapping) else None
                checks["leakage_verdict"] = verdict
                if verdict != "pass":
                    errors.append(f"leakage audit failed: verdict={verdict!r}, report={report!r}")
            except Exception as exc:  # noqa: BLE001 - surface audit failures as blocking
                errors.append(f"leakage audit raised {type(exc).__name__}: {exc}")

    return PreflightResult(not errors, tuple(errors), tuple(warnings), checks)
