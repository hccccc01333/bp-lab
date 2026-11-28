"""Rework-aware runner: run the 8 data variants under the frozen V1 protocol.

Protocol identity with A01-A06
------------------------------
* task interface ``BPPolicy`` / ``coach_prediction``;
* ``bp_dataset_v1`` + ``forward_v1`` windows, ``kpl_global_bp`` only;
* ``full_legal_pool`` candidates; Top-1/3/5, NLL, Brier, ECE, coverage;
* same 160-decision test set (the archived A01 tier_b decisions), same train
  and val budgets (160 each), seed 42, n_boot=500, paired Top-3 delta vs the
  archived A01 predictions with series-clustered bootstrap + sign test;
* one carrier algorithm (A01 conditional frequency, deterministic) so only the
  training corpus and its declared per-decision adjustments change.

The standard runner's five-file archive contract is reused verbatim via
``runner._write_artifacts``.  Failed arms are archived with an explicit verdict
(``invalid`` / ``unsupported`` where preflight or mapping blocks them); metrics
of unrun arms are never fabricated.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from research.core.candidate_policy import FULL_LEGAL_POOL
from research.core.interfaces import Prediction
from research.datasets.rework_variants import (
    BY_VALIDITY,
    REWORK_RUNNER_TAG,
    VARIANTS,
    ReworkVariant,
    provenance_for,
)
from research.experiments.preflight import call_supported, lazy_import, preflight
from research.experiments.runner import (
    DEFAULT_OUT_DIR,
    _ci_bounds,
    _test_stale_rate,
    _write_artifacts,
    classify_verdict,
)
from research.methods.statistical.rework_frequency import ReworkFrequencyPolicy
from research import RESEARCH_LAB_VERSION

SAMPLE = 160
N_BOOT = 500
SEED = 42
MAX_TRAIN_TASKS = 4000
REFERENCE_VARIANT = "tier_b"
A01_ARCHIVE_ID = "BP-A-REC-001"

_reference_cache: dict[tuple[int, int], Any] = {}


def variant_config(
    variant: ReworkVariant,
    *,
    seed: int = SEED,
    meta_rate_mode: str = "lagged",
) -> dict[str, Any]:
    """Build a lab-shaped config; extra keys declare the rework runner contract."""
    index = list(VARIANTS).index(variant.key) + 1
    return {
        "experiment_id": f"BP-RW-REC-{index:03d}",
        # Empty key keeps the frozen A01-A06 registry / preflight algorithm-key
        # mapping intact; the record still carries R01..R08 for reporting.
        "experiment_key": "",
        "task": "coach_prediction",
        "algorithm": "frequency",
        "dataset_version": "bp_dataset_v1",
        "split_version": "forward_v1",
        "ruleset": "kpl_global_bp",
        "validity": variant.validity,
        "meta_rate_mode": meta_rate_mode,
        "candidate_policy": "full_legal_pool",
        "seed": int(seed),
        "primary_metric": "top3",
        "baseline": "A01_frequency",
        "max_train_tasks": MAX_TRAIN_TASKS,
        "hyperparams": {"alpha": 1.0, "markov_weight": 0.25},
        "task_adjustment_support": REWORK_RUNNER_TAG,
        "variant_key": variant.key,
        "evaluation_corpus": f"{REFERENCE_VARIANT} / archived A01 test decisions",
        "carrier_algorithm": "A01 Frequency/Markov (deterministic)",
    }


def _build_bundle(cfg: Mapping[str, Any], *, sample: int, seed: int) -> Any:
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
        as_of_date="2026-10-31",
        sample_limit=sample,
        seed=seed,
        synthetic=False,
        n_decisions=sample,
        candidate_policy=cfg["candidate_policy"],
        validity=cfg["validity"],
        meta_rate_mode=cfg.get("meta_rate_mode", "lagged"),
        rolling_origin="FINAL",
        blind_test=False,
        apply_task_adjustments=True,
    )


def reference_bundle(*, sample: int = SAMPLE, seed: int = SEED) -> Any:
    """The frozen A01 tier_b bundle; its test split is the shared eval corpus."""
    key = (sample, seed)
    if key in _reference_cache:
        return _reference_cache[key]
    ref_cfg = variant_config(VARIANTS[REFERENCE_VARIANT], seed=seed)
    bundle = _build_bundle(ref_cfg, sample=sample, seed=seed)
    _reference_cache[key] = bundle
    return bundle


def _archived_baseline(tasks: Sequence[Any], out_dir: Path) -> tuple[list[Prediction], str]:
    """Load the archived A01 predictions; never refit on evaluation labels."""
    path = out_dir / A01_ARCHIVE_ID / "predictions.parquet"
    if not path.exists():
        raise RuntimeError(
            f"archived A01 baseline not found at {path}; refusing to refit on test labels"
        )
    frame = pd.read_parquet(path)
    wanted = {str(t.decision_id) for t in tasks}
    found = {str(x) for x in frame["decision_id"]}
    missing = wanted - found
    if missing:
        raise RuntimeError(
            f"archived A01 baseline lacks {len(missing)} evaluation decision_ids "
            f"(e.g. {sorted(missing)[:3]}); refusing a non-paired comparison"
        )
    by_id: dict[str, Prediction] = {}
    for row in frame.itertuples(index=False):
        by_id[str(row.decision_id)] = Prediction(
            candidate_ids=tuple(int(x) for x in row.candidate_ids),
            scores=tuple(float(x) for x in row.scores),
            ranking=tuple(int(x) for x in row.ranking),
            latency_ms=float(row.latency_ms),
            candidate_policy=str(row.candidate_policy),
            score_kind=str(getattr(row, "score_kind", "prob")),
        )
    return [by_id[str(t.decision_id)] for t in tasks], f"archived A01 predictions ({path})"


def run_rework_variant(
    variant_key: str,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    sample: int = SAMPLE,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    baseline_dir: str | Path | None = None,
    meta_rate_mode: str = "lagged",
) -> dict[str, Any]:
    """Execute one variant and archive exactly five files.

    ``baseline_dir`` locates the archived A01 predictions used as the paired
    reference; it defaults to ``out_dir`` so normal runs stay self-contained.
    """
    if variant_key not in VARIANTS:
        raise KeyError(f"unknown variant {variant_key!r}; known: {list(VARIANTS)}")
    variant = VARIANTS[variant_key]
    cfg = variant_config(variant, seed=seed, meta_rate_mode=meta_rate_mode)
    out_dir = Path(out_dir)
    archive_dir = out_dir / str(cfg["experiment_id"])
    started = time.perf_counter()

    record: dict[str, Any] = {
        "experiment_id": cfg["experiment_id"],
        "experiment_key": cfg["experiment_key"],
        "variant_key": variant.key,
        "variant_description": variant.description,
        "task": cfg["task"],
        "algorithm": cfg["algorithm"],
        "carrier_algorithm": cfg["carrier_algorithm"],
        "dataset_version": cfg["dataset_version"],
        "split_version": cfg["split_version"],
        "ruleset": cfg["ruleset"],
        "validity": cfg["validity"],
        "task_adjustment": variant.adjustment,
        "task_adjustment_support": REWORK_RUNNER_TAG,
        "games_path": str(variant.games_path),
        "variant_provenance": provenance_for(variant.validity),
        "validity_audit": {},
        "meta_rate_mode": meta_rate_mode,
        "version_audit": {},
        "n_games_dropped": 0,
        "caveat": "",
        "candidate_policy": cfg["candidate_policy"],
        "seed": seed,
        "primary_metric": cfg["primary_metric"],
        "baseline": cfg["baseline"],
        "max_train_tasks": MAX_TRAIN_TASKS,
        "hyperparams": dict(cfg["hyperparams"]),
        "synthetic": False,
        "sample": sample,
        "n_boot": n_boot,
        "research_lab_version": RESEARCH_LAB_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "verdict": "insufficient_evidence",
        "failure_reason": "",
        "warnings": [],
        "n_train": 0,
        "n_val": 0,
        "n_test": 0,
        "evaluation_corpus": cfg["evaluation_corpus"],
        "task_adjustment_audit": {},
        "fit_adjustment_audit": {},
        "evaluation": {},
        "comparison": {},
        "calibration": {},
        "leakage_audit": {},
    }
    warnings: list[str] = record["warnings"]
    policy: Any = None
    predictions: list[Prediction] = []
    test: list[Any] = []

    try:
        pf = preflight(cfg)
        warnings.extend(pf.warnings)
        if not pf.ok:
            raise RuntimeError("preflight: " + "; ".join(pf.errors))

        ref = reference_bundle(sample=sample, seed=seed)
        test = list(ref.test)
        if not test:
            raise RuntimeError("reference benchmark produced no test decisions")

        bundle = _build_bundle(cfg, sample=sample, seed=seed)
        train = list(getattr(bundle, "train", []))[:MAX_TRAIN_TASKS]
        val = list(getattr(bundle, "val", []))
        if not train:
            raise RuntimeError(f"variant {variant.key} produced no train decisions")
        record["n_train"], record["n_val"], record["n_test"] = len(train), len(val), len(test)
        warnings.extend(str(w) for w in getattr(bundle, "warnings", []))
        record["data_cutoff"] = str(getattr(bundle, "data_cutoff", ""))
        record["validity"] = str(getattr(bundle, "validity", cfg["validity"]))
        record["games_path"] = str(getattr(bundle, "games_path", "") or "")
        record["n_games_dropped"] = int(getattr(bundle, "n_games_dropped", 0) or 0)
        record["meta_rate_mode"] = str(getattr(bundle, "meta_rate_mode", "full_corpus"))
        record["version_audit"] = dict(getattr(bundle, "version_audit", {}) or {})
        record["validity_audit"] = dict(getattr(bundle, "validity_audit", {}) or {})

        pf = preflight(
            cfg,
            tasks=train + val + test,
            validity_audit=record["validity_audit"] or None,
        )
        warnings.extend(w for w in pf.warnings if w not in warnings)
        if not pf.ok:
            raise RuntimeError("preflight(audit): " + "; ".join(pf.errors))

        adjustment = (getattr(bundle, "task_adjustments", {}) or {}).get("train") or {}
        if variant.needs_task_adjustment:
            if adjustment.get("hero_masks") is None and variant.adjustment in ("hero_mask", "both"):
                raise RuntimeError("hero masks were not materialised for hero-mask variant")
            if (adjustment.get("sample_weights") is None
                    and variant.adjustment in ("sample_weight", "both")):
                raise RuntimeError("sample weights were not materialised for soft variant")
        else:
            if adjustment.get("hero_masks") is not None or adjustment.get("sample_weights") is not None:
                raise RuntimeError("unexpected per-decision adjustment on a game-level variant")
        record["task_adjustment_audit"] = dict(adjustment.get("audit") or {})
        if adjustment.get("note"):
            warnings.append(str(adjustment["note"]))

        hp = dict(cfg["hyperparams"])
        policy = ReworkFrequencyPolicy(
            alpha=float(hp.get("alpha", 1.0)),
            markov_weight=float(hp.get("markov_weight", 0.25)),
            n_game_buckets=int(hp.get("n_game_buckets", 5)),
            seed=seed,
        )
        policy.fit(
            train,
            val,
            hero_masks=adjustment.get("hero_masks"),
            sample_weights=adjustment.get("sample_weights"),
        )
        record["fit_adjustment_audit"] = dict(getattr(policy, "adjustment_audit", {}) or {})
        predictions = [policy.predict(task) for task in test]

        evaluation = lazy_import("research.evaluation")
        if evaluation is None:
            raise RuntimeError("research.evaluation is unavailable")
        eval_metrics = call_supported(
            evaluation.evaluate_policy,
            predictions=predictions,
            tasks=test,
            candidate_policy=FULL_LEGAL_POOL,
            n_boot=n_boot,
            seed=seed,
        )
        record["evaluation"] = dict(eval_metrics)
        record.update({k: v for k, v in eval_metrics.items() if k != "warnings"})
        warnings.extend(str(w) for w in eval_metrics.get("warnings", []))

        baseline_preds, baseline_source = _archived_baseline(test, Path(baseline_dir) if baseline_dir else out_dir)
        record["baseline_source"] = baseline_source
        comparison = call_supported(
            evaluation.paired_compare,
            preds_a=predictions,
            preds_b=baseline_preds,
            tasks=test,
            metric=cfg["primary_metric"],
            n_boot=n_boot,
            seed=seed,
        )
        record["comparison"] = dict(comparison)
        warnings.extend(str(w) for w in comparison.get("warnings", []))

        calibration = call_supported(
            evaluation.calibration_report, predictions=predictions, tasks=test, n_bins=10
        )
        record["calibration"] = dict(calibration)

        audit = call_supported(
            evaluation.audit_leakage,
            tasks=train + val + test,
            validity_audit=record["validity_audit"] or None,
        )
        record["leakage_audit"] = dict(audit)
        if audit.get("verdict") not in (None, "pass"):
            warnings.append("leakage audit failed; verdict forced to invalid")

        verdict = classify_verdict("ok", comparison, audit, available=True)
        stale_rate = _test_stale_rate(record["validity_audit"], split="test")
        if stale_rate > 0.0:
            warnings.append(
                f"stale_game_rate={stale_rate:.4f} on the reported test split; verdict invalid"
            )
            verdict = "invalid"
        leak_declared = bool(
            record["validity_audit"].get("meta_rate_asof_leak")
            or audit.get("meta_rate_asof_leak")
        )
        if leak_declared:
            record["caveat"] = (
                "Validity audit declares meta_rate_asof_leak=True: heroes.parquet pick/ban "
                "rates span the whole corpus. Any positive result is at most "
                "supports_improvement, never a verified win."
            )
            warnings.append("meta_rate_asof_leak declared; positive claims carry a caveat")
        record["verdict"] = verdict
    except Exception as exc:  # noqa: BLE001 - every failure is archived, never silent
        record["status"] = "invalid"
        record["verdict"] = "unsupported" if isinstance(exc, NotImplementedError) else "invalid"
        record["failure_reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        record["runtime_seconds"] = round(time.perf_counter() - started, 4)
        if not predictions:
            try:
                from research.experiments.runner import _uniform_predictions

                predictions = _uniform_predictions(test) if test else []
            except Exception:  # noqa: BLE001 - keep the five-file contract
                predictions = []
        _write_artifacts(archive_dir, cfg, record, predictions, test, policy)
    return record


def run_all(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    sample: int = SAMPLE,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    meta_rate_mode: str = "lagged",
) -> list[dict[str, Any]]:
    """Run all eight variants in a fixed, reproducible order."""
    return [
        run_rework_variant(
            key,
            out_dir,
            sample=sample,
            n_boot=n_boot,
            seed=seed,
            meta_rate_mode=meta_rate_mode,
        )
        for key in VARIANTS
    ]
