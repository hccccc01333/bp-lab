"""P1 A05 pre-registered feature/order ablation (dry-run by default).

The confirmatory design is a 3 feature mode x 2 training order matrix.  Each
cell is evaluated at fixed epochs 4/8/12 and with validation-NLL early stopping.
Fixed checkpoints share one 12-epoch trajectory through ``epoch_callback``;
early stopping is a separate fit because it can terminate the trajectory.

All cells use the same V4 ``NOV_BLIND`` cohort, train budget, validation tasks,
optimizer, batch size and seeds.  No A01 predictions or generic-runner fallback
are used: every contrast is paired between A05 ablation cells.  The primary
endpoint is micro Top-3 for ``full - context_only`` at fixed epoch 8 under the
fixed order.  Uncertainty uses an outer model-seed / inner series-cluster
bootstrap, with Holm correction inside each schedule x aggregation family.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from research.experiments.preflight import _ensure_project_src

_ensure_project_src()

from kplbp.bench.metrics import ece  # noqa: E402
from research.benchmarks.rolling import NOV_BLIND, build_rolling_benchmark  # noqa: E402
from research.benchmarks.coach_prediction.benchmark import split_windows_scope  # noqa: E402
from research.evaluation import audit_leakage  # noqa: E402
from research.evaluation.metrics import score_prediction  # noqa: E402
from research.experiments.runner import _git_provenance  # noqa: E402
from research.methods.deep_learning.transformer import TransformerPolicy  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = PROJECT_ROOT / "reports" / "a05_ablation"
PROTOCOL_ID = "P1-A05-ABLATION-V1"
FEATURE_MODES = ("full", "context_only", "prefix_only")
ORDERS = ("fixed", "shuffle")
FIXED_EPOCHS = (4, 8, 12)
SCHEDULES = ("fixed_4", "fixed_8", "fixed_12", "early_stop")
SEEDS = (42, 43, 44)
DEFAULT_MAX_TRAIN_TASKS = 50_000
DEFAULT_N_BOOT = 1_000
BOOTSTRAP_SEED = 42
BATCH_SIZE = 32
EARLY_STOPPING_EPOCHS = 12
PATIENCE = 2
MIN_DELTA = 1e-4
METRICS = ("top1", "top3", "nll", "ece")
LOWER_IS_BETTER = frozenset({"nll", "ece"})
AGGREGATIONS = ("micro", "series_macro")
ECE_BINS = 10

SMOKE_MAX_TRAIN_TASKS = 2_000
SMOKE_SEEDS = (42,)
SMOKE_FEATURE_MODES = ("full", "context_only")
SMOKE_ORDERS = ("fixed",)
SMOKE_SCHEDULES = ("fixed_4", "early_stop")
SMOKE_N_BOOT = 100

BASE_HYPERPARAMS: dict[str, Any] = {
    "d_model": 32,
    "n_layers": 1,
    "nhead": 2,
    "max_len": 12,
    "lr": 1e-3,
    "batch_size": BATCH_SIZE,
}

CONTRASTS: tuple[dict[str, str], ...] = (
    {
        "name": "full_minus_context_only_fixed_order",
        "treatment_feature": "full",
        "control_feature": "context_only",
        "order": "fixed",
        "role": "primary",
    },
    {
        "name": "full_minus_prefix_only_fixed_order",
        "treatment_feature": "full",
        "control_feature": "prefix_only",
        "order": "fixed",
        "role": "secondary",
    },
    {
        "name": "shuffle_minus_fixed_full_features",
        "treatment_feature": "full",
        "control_feature": "full",
        "order": "shuffle",
        "role": "secondary",
    },
    {
        "name": "full_minus_context_only_shuffle_order",
        "treatment_feature": "full",
        "control_feature": "context_only",
        "order": "shuffle",
        "role": "secondary",
    },
    {
        "name": "full_minus_prefix_only_shuffle_order",
        "treatment_feature": "full",
        "control_feature": "prefix_only",
        "order": "shuffle",
        "role": "secondary",
    },
    {
        "name": "fixed_4_minus_fixed_8_full_fixed_order",
        "treatment_feature": "full",
        "control_feature": "full",
        "order": "fixed",
        "treatment_schedule": "fixed_4",
        "control_schedule": "fixed_8",
        "role": "secondary",
    },
    {
        "name": "fixed_12_minus_fixed_8_full_fixed_order",
        "treatment_feature": "full",
        "control_feature": "full",
        "order": "fixed",
        "treatment_schedule": "fixed_12",
        "control_schedule": "fixed_8",
        "role": "secondary",
    },
    {
        "name": "early_stop_minus_fixed_8_full_fixed_order",
        "treatment_feature": "full",
        "control_feature": "full",
        "order": "fixed",
        "treatment_schedule": "early_stop",
        "control_schedule": "fixed_8",
        "role": "secondary",
    },
    {
        "name": "fixed_4_minus_fixed_8_full_shuffle_order",
        "treatment_feature": "full",
        "control_feature": "full",
        "order": "shuffle",
        "treatment_schedule": "fixed_4",
        "control_schedule": "fixed_8",
        "role": "secondary",
    },
    {
        "name": "fixed_12_minus_fixed_8_full_shuffle_order",
        "treatment_feature": "full",
        "control_feature": "full",
        "order": "shuffle",
        "treatment_schedule": "fixed_12",
        "control_schedule": "fixed_8",
        "role": "secondary",
    },
    {
        "name": "early_stop_minus_fixed_8_full_shuffle_order",
        "treatment_feature": "full",
        "control_feature": "full",
        "order": "shuffle",
        "treatment_schedule": "early_stop",
        "control_schedule": "fixed_8",
        "role": "secondary",
    },
)


@dataclass(frozen=True)
class ArmSpec:
    """One pre-registered matrix cell."""

    arm_id: str
    feature_mode: str
    order: str
    schedule: str
    checkpoint_epoch: int | None
    early_stopping: bool


@dataclass
class RunSettings:
    """Resolved CLI settings, including whether they are confirmatory."""

    seeds: tuple[int, ...]
    max_train_tasks: int
    n_boot: int
    feature_modes: tuple[str, ...]
    orders: tuple[str, ...]
    schedules: tuple[str, ...]
    smoke: bool
    out_dir: Path

    @property
    def status(self) -> str:
        if self.smoke:
            return "smoke_non_confirmatory"
        if (
            self.seeds == SEEDS
            and self.max_train_tasks == DEFAULT_MAX_TRAIN_TASKS
            and self.n_boot == DEFAULT_N_BOOT
            and self.feature_modes == FEATURE_MODES
            and self.orders == ORDERS
            and self.schedules == SCHEDULES
        ):
            return "pre_registered"
        return "non_confirmatory_override"

    @property
    def claim_allowed(self) -> bool:
        return self.status == "pre_registered"


def arm_id(feature: str, order: str, schedule: str) -> str:
    """Stable filesystem-safe identifier for one cell."""

    return f"{feature}__{order}__{schedule}"


def make_arms(settings: RunSettings) -> tuple[ArmSpec, ...]:
    """Materialise the Cartesian matrix in a deterministic order."""

    arms: list[ArmSpec] = []
    for feature in settings.feature_modes:
        for order in settings.orders:
            for schedule in settings.schedules:
                if schedule.startswith("fixed_"):
                    epoch = int(schedule.removeprefix("fixed_"))
                    if epoch not in FIXED_EPOCHS:
                        raise ValueError(f"unknown fixed schedule {schedule!r}")
                    arms.append(ArmSpec(arm_id(feature, order, schedule), feature, order, schedule, epoch, False))
                elif schedule == "early_stop":
                    arms.append(ArmSpec(arm_id(feature, order, schedule), feature, order, schedule, None, True))
                else:
                    raise ValueError(f"unknown schedule {schedule!r}")
    if len({item.arm_id for item in arms}) != len(arms):
        raise ValueError("ablation matrix contains duplicate arm ids")
    return tuple(arms)


def build_plan(settings: RunSettings) -> dict[str, Any]:
    """Return a data-free dry-run plan; this function never writes or fits."""

    arms = make_arms(settings)
    trajectory_keys = {(a.feature_mode, a.order) for a in arms}
    fixed_epochs = {
        (a.feature_mode, a.order): max(
            item.checkpoint_epoch or 0 for item in arms if item.feature_mode == a.feature_mode and item.order == a.order
        )
        for a in arms
    }
    return {
        "protocol_id": PROTOCOL_ID,
        "status": settings.status,
        "dry_run": True,
        "would_train": False,
        "would_write": False,
        "claim_allowed": settings.claim_allowed,
        "output_dir": str(settings.out_dir),
        "data": {
            "origin": NOV_BLIND.name,
            "meta_rate_mode": "asof_full",
            "validity": "rework_tier_b",
            "eval_games_path": NOV_BLIND.eval_games_path,
            "split_windows": {key: list(value) for key, value in NOV_BLIND.split_windows.items()},
            "as_of_date": NOV_BLIND.as_of_dates["test"],
            "same_cohort_for_every_cell": True,
        },
        "matrix": {
            "feature_modes": list(settings.feature_modes),
            "orders": list(settings.orders),
            "schedules": list(settings.schedules),
            "n_cells": len(arms),
            "cells": [asdict(item) for item in arms],
        },
        "budget": {
            "max_train_tasks": settings.max_train_tasks,
            "seeds": list(settings.seeds),
            "batch_size": BATCH_SIZE,
            "base_hyperparams": dict(BASE_HYPERPARAMS),
            "early_stopping": {
                "enabled": any(a.early_stopping for a in arms),
                "max_epochs": EARLY_STOPPING_EPOCHS,
                "patience": PATIENCE,
                "min_delta": MIN_DELTA,
                "monitor": "validation NLL",
            },
            "n_training_trajectories": len(trajectory_keys) * len(settings.seeds) * 2
            if any(a.early_stopping for a in arms)
            else len(trajectory_keys) * len(settings.seeds),
            "fixed_trajectory_epochs": {
                f"{feature}/{order}": epoch for (feature, order), epoch in sorted(fixed_epochs.items())
            },
        },
        "analysis": {
            "metrics": list(METRICS),
            "primary": "micro Top-3: full - context_only, fixed order, fixed epoch 8",
            "aggregations": list(AGGREGATIONS),
            "bootstrap": {
                "type": "hierarchical outer-seed x inner-series paired bootstrap",
                "outer_cluster": "model_seed",
                "inner_cluster": "series_id",
                "resamples": settings.n_boot,
                "seed": BOOTSTRAP_SEED,
                "same_draws_across_arms_and_metrics_within_family": True,
                "ece": "recomputed from binned sufficient statistics inside every resample",
            },
            "multiplicity": {
                "method": "Holm step-down",
                "alpha": 0.05,
                "family": "schedule x aggregation x all available contrasts x 4 metrics",
            },
            "contrasts": list(CONTRASTS),
        },
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cohort_frame(tasks: Sequence[Any]) -> pd.DataFrame:
    """Freeze the exact evaluation cohort and its canonical content hash."""

    rows = []
    for task in tasks:
        rows.append(
            {
                "decision_id": str(task.decision_id),
                "series_id": str(task.series_id),
                "league_id": str(task.league_id),
                "phase": str(task.phase),
                "side": str(task.side),
                "as_of_date": str(task.as_of_date)[:10],
                "expert_hero_id": int(task.expert_hero_id),
                "expert_index": int(task.expert_index),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("NOV_BLIND benchmark produced no evaluation decisions")
    if not frame["decision_id"].is_unique:
        raise ValueError("NOV_BLIND cohort contains duplicate decision ids")
    if not frame["series_id"].str.strip().ne("").all():
        raise ValueError("NOV_BLIND cohort contains missing series ids")
    if not frame["as_of_date"].between("2026-11-01", "2026-11-30").all():
        raise ValueError("NOV_BLIND cohort contains a decision outside November 2026")
    text = "\n".join(
        f"{row.decision_id}|{row.series_id}|{row.expert_hero_id}"
        for row in frame.itertuples(index=False)
    )
    frame.attrs["cohort_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return frame


def build_cohort(settings: RunSettings) -> tuple[Any, list[Any], list[Any], pd.DataFrame, dict[str, Any]]:
    """Build and audit one shared V4 blind cohort before any model is fitted."""

    bundle = build_rolling_benchmark(
        NOV_BLIND.name,
        split="test",
        seed=42,
        synthetic=False,
        validity="rework_tier_b",
        meta_rate_mode="asof_full",
    )
    train_all = list(bundle.train)
    train = train_all[: settings.max_train_tasks]
    val = list(bundle.val)
    test = list(bundle.test)
    if not train or not val or not test:
        raise ValueError(
            f"NOV_BLIND splits must be non-empty; got train={len(train)}, val={len(val)}, test={len(test)}"
        )
    cohort = _cohort_frame(test)
    with split_windows_scope(bundle.split_windows):
        leakage = audit_leakage(train + val + test, validity_audit=dict(bundle.validity_audit))
    if leakage.get("verdict") != "pass":
        raise ValueError(f"NOV_BLIND leakage audit failed: {leakage}")
    if bundle.meta_rate_mode != "asof_full":
        raise ValueError(f"A05 ablation requires V4 asof_full, got {bundle.meta_rate_mode!r}")
    if leakage.get("meta_rate_asof_leak"):
        raise ValueError("V4 as-of meta-rate audit still reports a leak")
    data_audit = {
        "n_train_available": len(train_all),
        "n_train_used": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "n_series": int(cohort["series_id"].nunique()),
        "cohort_sha256": str(cohort.attrs["cohort_sha256"]),
        "data_cutoff": str(bundle.data_cutoff),
        "validity": str(bundle.validity),
        "validity_audit": dict(bundle.validity_audit),
        "version_audit": dict(bundle.version_audit),
        "corpus_provenance": dict(bundle.corpus_provenance),
        "split_windows": {key: list(value) for key, value in bundle.split_windows.items()},
        "leakage_audit": leakage,
        "warnings": [str(value) for value in bundle.warnings],
        "train_order_sha256": hashlib.sha256(
            "\n".join(str(task.decision_id) for task in train).encode("utf-8")
        ).hexdigest(),
    }
    return bundle, train, val, cohort, data_audit


def _policy_kwargs(
    feature: str,
    order: str,
    seed: int,
    *,
    epochs: int,
    early_stopping: bool,
    epoch_callback: Callable[[int, float, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    return {
        **BASE_HYPERPARAMS,
        "epochs": epochs,
        "seed": seed,
        "feature_mode": feature,
        "shuffle_train": order == "shuffle",
        "early_stopping": early_stopping,
        "patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "epoch_callback": epoch_callback,
    }


def score_policy(policy: Any, tasks: Sequence[Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score full-legal-pool predictions and retain both raw and metric rows."""

    prediction_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    for task in tasks:
        pred = policy.predict(task)
        if pred.candidate_policy != "full_legal_pool" or pred.score_kind != "prob":
            raise ValueError(
                f"{task.decision_id}: expected full_legal_pool probability predictions, "
                f"got {pred.candidate_policy}/{pred.score_kind}"
            )
        probs, values = score_prediction(pred, task)
        if not np.isfinite(probs).all() or not np.isclose(probs.sum(), 1.0, atol=1e-8):
            raise ValueError(f"{task.decision_id}: invalid legal probability vector")
        if values["illegal_mask_violations"] > 0 or values["legal_mass_error"] > 1e-6:
            raise ValueError(f"{task.decision_id}: prediction violates the legal-mask contract")
        prediction_rows.append(
            {
                "decision_id": str(task.decision_id),
                "series_id": str(task.series_id),
                "league_id": str(task.league_id),
                "phase": str(task.phase),
                "side": str(task.side),
                "as_of_date": str(task.as_of_date)[:10],
                "expert_hero_id": int(task.expert_hero_id),
                "expert_index": int(task.expert_index),
                "candidate_ids": [int(value) for value in pred.candidate_ids],
                "scores": [float(value) for value in pred.scores],
                "ranking": [int(value) for value in pred.ranking],
                "latency_ms": float(pred.latency_ms),
                "candidate_policy": pred.candidate_policy,
                "score_kind": pred.score_kind,
            }
        )
        metric_rows.append(
            {
                "decision_id": str(task.decision_id),
                "series_id": str(task.series_id),
                "league_id": str(task.league_id),
                "phase": str(task.phase),
                "side": str(task.side),
                "as_of_date": str(task.as_of_date)[:10],
                "expert_hero_id": int(task.expert_hero_id),
                "top1": float(values["top1"]),
                "top3": float(values["top3"]),
                "nll": float(values["nll"]),
                "confidence": float(values["confidence"]),
                "latency_ms": float(values["latency_ms"]),
            }
        )
    return pd.DataFrame(prediction_rows), pd.DataFrame(metric_rows)


def _run_one_arm(
    spec: ArmSpec,
    seed: int,
    *,
    train: Sequence[Any],
    val: Sequence[Any],
    test: Sequence[Any],
    out_dir: Path,
    policy_factory: Callable[..., Any] = TransformerPolicy,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit/evaluate one cell.  Fixed arms may supply an already-fitted policy."""

    path = out_dir / "predictions" / spec.arm_id / f"seed_{seed}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    policy = policy_factory(
        **_policy_kwargs(
            spec.feature_mode,
            spec.order,
            seed,
            epochs=spec.checkpoint_epoch or EARLY_STOPPING_EPOCHS,
            early_stopping=spec.early_stopping,
        )
    )
    policy.fit(list(train), list(val))
    fit_seconds = time.perf_counter() - started
    eval_started = time.perf_counter()
    predictions, metrics = score_policy(policy, test)
    eval_seconds = time.perf_counter() - eval_started
    metrics.insert(0, "seed", int(seed))
    metrics.insert(0, "schedule", spec.schedule)
    metrics.insert(0, "order", spec.order)
    metrics.insert(0, "feature_mode", spec.feature_mode)
    metrics.insert(0, "arm_id", spec.arm_id)
    predictions.to_parquet(path, index=False)
    model_path = out_dir / "models" / spec.arm_id / f"seed_{seed}.pt"
    policy.save(model_path)
    meta = dict(getattr(policy, "meta", {}))
    record = {
        **asdict(spec),
        "seed": int(seed),
        "status": "ok",
        "fit_seconds": round(fit_seconds, 4),
        "eval_seconds": round(eval_seconds, 4),
        "runtime_seconds": round(time.perf_counter() - started, 4),
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "policy_meta": meta,
        "predictions_path": str(path.relative_to(out_dir)),
        "model_path": str(model_path.relative_to(out_dir)),
    }
    return metrics, record


def run_matrix(
    settings: RunSettings,
    *,
    train: Sequence[Any],
    val: Sequence[Any],
    test: Sequence[Any],
    out_dir: Path,
    policy_factory: Callable[..., Any] = TransformerPolicy,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run all cells, sharing one callback trajectory for fixed checkpoints."""

    arms = make_arms(settings)
    all_metrics: list[pd.DataFrame] = []
    records: list[dict[str, Any]] = []
    for seed in settings.seeds:
        for feature in settings.feature_modes:
            for order in settings.orders:
                group = [a for a in arms if a.feature_mode == feature and a.order == order]
                fixed = [a for a in group if not a.early_stopping]
                early = [a for a in group if a.early_stopping]
                fitted_policy: Any | None = None
                trajectory_seconds = 0.0
                validation_history: list[dict[str, Any]] = []
                if fixed:
                    checkpoints = {a.checkpoint_epoch for a in fixed}
                    max_epoch = max(int(epoch) for epoch in checkpoints if epoch is not None)
                    captured: dict[int, dict[str, Any]] = {}

                    def callback(epoch: int, val_nll: float, state: dict[str, Any]) -> None:
                        validation_history.append({"epoch": int(epoch), "val_nll": float(val_nll)})
                        if epoch in checkpoints:
                            captured[epoch] = state

                    trajectory_started = time.perf_counter()
                    fitted_policy = policy_factory(
                        **_policy_kwargs(
                            feature,
                            order,
                            seed,
                            epochs=max_epoch,
                            early_stopping=False,
                            epoch_callback=callback,
                        )
                    )
                    fitted_policy.fit(list(train), list(val))
                    trajectory_seconds = time.perf_counter() - trajectory_started
                    missing = sorted(int(epoch) for epoch in checkpoints if epoch not in captured)
                    if missing:
                        raise RuntimeError(f"{feature}/{order}: missing fixed checkpoints {missing}")
                    for spec in fixed:
                        eval_started = time.perf_counter()
                        fitted_policy.model.load_state_dict(captured[int(spec.checkpoint_epoch)])
                        model_path = out_dir / "models" / spec.arm_id / f"seed_{seed}.pt"
                        fitted_policy.save(model_path)
                        predictions, metrics = score_policy(fitted_policy, test)
                        eval_seconds = time.perf_counter() - eval_started
                        metrics.insert(0, "seed", int(seed))
                        metrics.insert(0, "schedule", spec.schedule)
                        metrics.insert(0, "order", spec.order)
                        metrics.insert(0, "feature_mode", spec.feature_mode)
                        metrics.insert(0, "arm_id", spec.arm_id)
                        path = out_dir / "predictions" / spec.arm_id / f"seed_{seed}.parquet"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        predictions.to_parquet(path, index=False)
                        all_metrics.append(metrics)
                        records.append(
                            {
                                **asdict(spec),
                                "seed": int(seed),
                                "status": "ok",
                                "fit_seconds": round(trajectory_seconds, 4),
                                "eval_seconds": round(eval_seconds, 4),
                                "runtime_seconds": round(trajectory_seconds + eval_seconds, 4),
                                "n_train": len(train),
                                "n_val": len(val),
                                "n_test": len(test),
                                "shared_trajectory": True,
                                "trajectory_max_epoch": max_epoch,
                                "validation_history": list(validation_history),
                                "policy_meta": dict(getattr(fitted_policy, "meta", {})),
                                "predictions_path": str(path.relative_to(out_dir)),
                                "model_path": str(model_path.relative_to(out_dir)),
                            }
                        )
                        print(
                            f"[a05-ablation] {spec.arm_id} seed={seed} "
                            f"checkpoint={spec.checkpoint_epoch} fit={trajectory_seconds:.2f}s",
                            flush=True,
                        )
                for spec in early:
                    metrics, record = _run_one_arm(
                        spec,
                        seed,
                        train=train,
                        val=val,
                        test=test,
                        out_dir=out_dir,
                        policy_factory=policy_factory,
                    )
                    all_metrics.append(metrics)
                    records.append(record)
                    print(
                        f"[a05-ablation] {spec.arm_id} seed={seed} "
                        f"best_epoch={record['policy_meta'].get('best_epoch')} "
                        f"fit={record['fit_seconds']:.2f}s",
                        flush=True,
                    )
    if not all_metrics:
        raise ValueError("ablation matrix produced no predictions")
    return pd.concat(all_metrics, ignore_index=True), records


def _series_stats(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Sufficient statistics for additive metrics and exact resampled ECE."""

    series_keys = sorted(frame["series_id"].astype(str).unique())
    n_series = len(series_keys)
    sums = np.zeros((n_series, 3), dtype=np.float64)
    counts = np.zeros(n_series, dtype=np.float64)
    bin_counts = np.zeros((n_series, ECE_BINS), dtype=np.float64)
    bin_conf = np.zeros((n_series, ECE_BINS), dtype=np.float64)
    bin_correct = np.zeros((n_series, ECE_BINS), dtype=np.float64)
    edges = np.linspace(0.0, 1.0, ECE_BINS + 1)
    for i, key in enumerate(series_keys):
        group = frame.loc[frame["series_id"].astype(str) == key]
        counts[i] = len(group)
        sums[i] = group[["top1", "top3", "nll"]].to_numpy(dtype=np.float64).sum(axis=0)
        confidence = group["confidence"].to_numpy(dtype=np.float64)
        correct = group["top1"].to_numpy(dtype=np.float64)
        bins = np.clip(np.digitize(confidence, edges) - 1, 0, ECE_BINS - 1)
        for b in range(ECE_BINS):
            mask = bins == b
            bin_counts[i, b] = int(mask.sum())
            bin_conf[i, b] = float(confidence[mask].sum())
            bin_correct[i, b] = float(correct[mask].sum())
    return {
        "series_keys": np.asarray(series_keys),
        "sums": sums,
        "counts": counts,
        "bin_counts": bin_counts,
        "bin_conf": bin_conf,
        "bin_correct": bin_correct,
    }


def _stack_stats(items: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Stack per-seed sufficient statistics for hierarchical resampling."""

    if not items:
        raise ValueError("cannot stack an empty statistics sequence")
    keys = tuple(items[0]["series_keys"])
    if any(tuple(item["series_keys"]) != keys for item in items):
        raise ValueError("cannot stack statistics with different series keys")
    return {
        "series_keys": np.asarray(keys),
        "sums": np.stack([item["sums"] for item in items]),
        "counts": np.stack([item["counts"] for item in items]),
        "bin_counts": np.stack([item["bin_counts"] for item in items]),
        "bin_conf": np.stack([item["bin_conf"] for item in items]),
        "bin_correct": np.stack([item["bin_correct"] for item in items]),
    }


def _point_value(stats: Mapping[str, np.ndarray], metric: str, aggregation: str) -> float:
    if metric == "ece":
        counts = stats["bin_counts"]
        total = counts.sum()
        if total <= 0:
            return float("nan")
        per_series = np.zeros(counts.shape[0], dtype=np.float64)
        series_total = counts.sum(axis=1)
        for b in range(ECE_BINS):
            n = counts[:, b]
            valid = n > 0
            weight = n[valid] / series_total[valid] if aggregation == "series_macro" else n[valid] / total
            per_series[valid] += (
                weight * np.abs(stats["bin_conf"][valid, b] / n[valid] - stats["bin_correct"][valid, b] / n[valid])
            )
        return float(per_series.mean()) if aggregation == "series_macro" else float(per_series.sum())
    column = {"top1": 0, "top3": 1, "nll": 2}[metric]
    sums = stats["sums"][:, column]
    counts = stats["counts"]
    if aggregation == "series_macro":
        return float(np.mean(sums / counts))
    return float(sums.sum() / counts.sum())


def _bootstrap_values(
    stats: Mapping[str, np.ndarray],
    metric: str,
    aggregation: str,
    seed_draws: np.ndarray,
    series_draws: np.ndarray,
) -> np.ndarray:
    """Vectorised inner-series resampling for every outer seed draw."""

    n_boot, n_seed_slots, _ = series_draws.shape
    if metric != "ece":
        column = {"top1": 0, "top3": 1, "nll": 2}[metric]
        selected_sums = stats["sums"][seed_draws[:, :, None], series_draws, column]
        selected_counts = stats["counts"][seed_draws[:, :, None], series_draws]
        if aggregation == "series_macro":
            values = (selected_sums / selected_counts).mean(axis=2)
        else:
            values = selected_sums.sum(axis=2) / selected_counts.sum(axis=2)
        return values.mean(axis=1)

    selected_counts_by_bin = np.zeros(
        (n_boot, n_seed_slots, ECE_BINS), dtype=np.float64
    )
    selected_conf_by_bin = np.zeros_like(selected_counts_by_bin)
    selected_correct_by_bin = np.zeros_like(selected_counts_by_bin)
    for b in range(ECE_BINS):
        selected_counts_by_bin[:, :, b] = stats["bin_counts"][
            seed_draws[:, :, None], series_draws, b
        ].sum(axis=2)
        selected_conf_by_bin[:, :, b] = stats["bin_conf"][
            seed_draws[:, :, None], series_draws, b
        ].sum(axis=2)
        selected_correct_by_bin[:, :, b] = stats["bin_correct"][
            seed_draws[:, :, None], series_draws, b
        ].sum(axis=2)
    total = selected_counts_by_bin.sum(axis=2)
    valid = selected_counts_by_bin > 0
    bin_error = np.zeros_like(selected_counts_by_bin)
    bin_error[valid] = selected_counts_by_bin[valid] * np.abs(
        selected_conf_by_bin[valid] / selected_counts_by_bin[valid]
        - selected_correct_by_bin[valid] / selected_counts_by_bin[valid]
    )
    error = bin_error.sum(axis=2)
    if aggregation == "micro":
        return (error / np.maximum(total, 1.0)).mean(axis=1)

    counts = stats["bin_counts"]
    n = counts.sum(axis=2)
    per_series = np.zeros(counts.shape[:2], dtype=np.float64)
    for b in range(ECE_BINS):
        valid = counts[:, :, b] > 0
        per_series[valid] += counts[:, :, b][valid] / n[valid] * np.abs(
            stats["bin_conf"][:, :, b][valid] / counts[:, :, b][valid]
            - stats["bin_correct"][:, :, b][valid] / counts[:, :, b][valid]
        )
    return per_series[seed_draws[:, :, None], series_draws].mean(axis=2).mean(axis=1)


def holm_adjust(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Holm step-down adjustment within one explicitly supplied family."""

    out = [dict(record) for record in records]
    valid = sorted(
        (row for row in out if np.isfinite(float(row.get("p_value", float("nan"))))),
        key=lambda row: float(row["p_value"]),
    )
    m = len(out)
    previous = 0.0
    for rank, row in enumerate(valid):
        adjusted = min(1.0, max(previous, (m - rank) * float(row["p_value"])))
        row["holm_adjusted_p"] = float(adjusted)
        row["holm_family_size"] = int(m)
        row["holm_significant_0_05"] = bool(adjusted < 0.05)
        previous = adjusted
    for row in out:
        row.setdefault("holm_adjusted_p", float("nan"))
        row.setdefault("holm_family_size", int(m))
        row.setdefault("holm_significant_0_05", False)
    return out


def summarize_arm_metrics(long: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Compute micro and series-macro endpoints per arm/seed and across seeds."""

    rows: list[dict[str, Any]] = []
    for (arm, seed), frame in long.groupby(["arm_id", "seed"], sort=True):
        for aggregation in AGGREGATIONS:
            stats = _series_stats(frame)
            row: dict[str, Any] = {
                "arm_id": str(arm),
                "feature_mode": str(frame["feature_mode"].iloc[0]),
                "order": str(frame["order"].iloc[0]),
                "schedule": str(frame["schedule"].iloc[0]),
                "seed": int(seed),
                "aggregation": aggregation,
                "n": int(len(frame)),
                "n_series": int(frame["series_id"].nunique()),
            }
            for metric in METRICS:
                row[metric] = _point_value(stats, metric, aggregation)
            rows.append(row)
    per_seed = pd.DataFrame(rows)
    summaries: list[dict[str, Any]] = []
    for (arm, aggregation), frame in per_seed.groupby(["arm_id", "aggregation"], sort=True):
        block: dict[str, Any] = {
            "arm_id": str(arm),
            "feature_mode": str(frame["feature_mode"].iloc[0]),
            "order": str(frame["order"].iloc[0]),
            "schedule": str(frame["schedule"].iloc[0]),
            "aggregation": str(aggregation),
            "n": int(frame["n"].iloc[0]),
            "n_series": int(frame["n_series"].iloc[0]),
            "n_seeds": int(len(frame)),
        }
        for metric in METRICS:
            values = frame[metric].to_numpy(dtype=np.float64)
            block[metric] = {
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "min": float(values.min()),
                "max": float(values.max()),
            }
        summaries.append(block)
    return per_seed, summaries


def _contrast_arms(contrast: Mapping[str, str], schedule: str) -> tuple[str, str]:
    order = contrast.get("order", "fixed")
    treatment_order = contrast.get("treatment_order", order)
    control_order = contrast.get("control_order", order)
    if contrast["name"] == "shuffle_minus_fixed_full_features":
        treatment_order, control_order = "shuffle", "fixed"
    treatment_schedule = contrast.get("treatment_schedule", schedule)
    control_schedule = contrast.get("control_schedule", schedule)
    treatment = arm_id(contrast["treatment_feature"], treatment_order, treatment_schedule)
    control = arm_id(contrast["control_feature"], control_order, control_schedule)
    return treatment, control


def analyze(
    long: pd.DataFrame,
    settings: RunSettings,
) -> dict[str, Any]:
    """Compute endpoints, hierarchical paired CIs and family-local Holm p-values."""

    required = {"arm_id", "feature_mode", "order", "schedule", "seed", "decision_id", "series_id", "top1", "top3", "nll", "confidence"}
    missing = required - set(long.columns)
    if missing:
        raise ValueError(f"decision metrics missing columns: {sorted(missing)}")
    if long.duplicated(["arm_id", "seed", "decision_id"]).any():
        raise ValueError("decision metrics contain duplicate arm/seed/decision rows")
    per_seed, summaries = summarize_arm_metrics(long)
    stats: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    cohort_ids: list[str] | None = None
    series_keys: list[str] | None = None
    for (arm, seed), frame in long.groupby(["arm_id", "seed"], sort=True):
        ids = frame["decision_id"].astype(str).tolist()
        keys = sorted(frame["series_id"].astype(str).unique())
        if cohort_ids is None:
            cohort_ids, series_keys = ids, keys
        elif ids != cohort_ids or keys != series_keys:
            raise ValueError(f"{arm} seed {seed}: cohort order/content differs from the shared cohort")
        stats[(str(arm), int(seed))] = _series_stats(frame)
    if not stats:
        raise ValueError("no decision metrics to analyze")

    seeds = sorted(int(value) for value in long["seed"].unique())
    contrasts: list[dict[str, Any]] = []
    for schedule in settings.schedules:
        # Cross-schedule contrasts reference arms from other schedules, so the
        # availability check must span the entire matrix, not just this family.
        available = set(long["arm_id"].astype(str).unique())
        family_contrasts: list[tuple[dict[str, str], str, str]] = []
        for contrast in CONTRASTS:
            if contrast.get("treatment_schedule", schedule) != schedule:
                continue
            treatment, control = _contrast_arms(contrast, schedule)
            if treatment in available and control in available:
                family_contrasts.append((contrast, treatment, control))
        if not family_contrasts:
            continue
        for aggregation in AGGREGATIONS:
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            seed_draws = rng.integers(0, len(seeds), size=(settings.n_boot, len(seeds)))
            series_draws = rng.integers(
                0, len(series_keys or []), size=(settings.n_boot, len(seeds), len(series_keys or []))
            )
            family: list[dict[str, Any]] = []
            for contrast, treatment, control in family_contrasts:
                for metric in METRICS:
                    boot_treatment = _bootstrap_values(
                        _stack_stats([stats[(treatment, seed)] for seed in seeds]),
                        metric,
                        aggregation,
                        seed_draws,
                        series_draws,
                    )
                    boot_control = _bootstrap_values(
                        _stack_stats([stats[(control, seed)] for seed in seeds]),
                        metric,
                        aggregation,
                        seed_draws,
                        series_draws,
                    )
                    per_seed_delta: list[dict[str, Any]] = []
                    for seed in seeds:
                        a = stats[(treatment, seed)]
                        b = stats[(control, seed)]
                        point_a = _point_value(a, metric, aggregation)
                        point_b = _point_value(b, metric, aggregation)
                        per_seed_delta.append(
                            {"seed": seed, "treatment": point_a, "control": point_b, "delta": point_a - point_b}
                        )
                    boot_delta = boot_treatment - boot_control
                    point = float(np.mean([row["delta"] for row in per_seed_delta]))
                    lo, hi = np.quantile(boot_delta, [0.025, 0.975])
                    lower = (1 + int(np.sum(boot_delta <= 0))) / (settings.n_boot + 1)
                    upper = (1 + int(np.sum(boot_delta >= 0))) / (settings.n_boot + 1)
                    p_value = float(min(1.0, 2.0 * min(lower, upper)))
                    family.append(
                        {
                            "schedule": schedule,
                            "aggregation": aggregation,
                            "contrast": contrast["name"],
                            "role": contrast["role"],
                            "treatment": treatment,
                            "control": control,
                            "metric": metric,
                            "delta": point,
                            "ci": [float(lo), float(hi)],
                            "p_value": p_value,
                            "p_value_method": "two-sided hierarchical bootstrap tails, (count+1)/(B+1)",
                            "n_boot": settings.n_boot,
                            "bootstrap_seed": BOOTSTRAP_SEED,
                            "n_seeds": len(seeds),
                            "n_series": len(series_keys or []),
                            "favorable_direction": bool(point < 0 if metric in LOWER_IS_BETTER else point > 0),
                            "per_seed": per_seed_delta,
                        }
                    )
            contrasts.extend(holm_adjust(family))

    primary_name = "full_minus_context_only_fixed_order"
    primary_schedule = "fixed_8" if settings.claim_allowed else next(
        (schedule for schedule in settings.schedules if any(row["schedule"] == schedule and row["contrast"] == primary_name for row in contrasts)),
        None,
    )
    primary = next(
        (
            row
            for row in contrasts
            if row["schedule"] == primary_schedule
            and row["aggregation"] == "micro"
            and row["contrast"] == primary_name
            and row["metric"] == "top3"
        ),
        None,
    )
    if primary is None:
        primary = {
            "schedule": primary_schedule,
            "aggregation": "micro",
            "contrast": primary_name,
            "metric": "top3",
            "status": "not_available_in_reduced_matrix",
            "claim_allowed": False,
        }
    primary["claim_allowed"] = settings.claim_allowed
    primary["conclusion"] = (
        "confirmatory evidence at Holm alpha 0.05"
        if settings.claim_allowed and primary.get("holm_significant_0_05") and primary.get("favorable_direction")
        else "no confirmatory claim (smoke/override or no Holm-significant favorable effect)"
    )
    return {
        "protocol_id": PROTOCOL_ID,
        "status": settings.status,
        "claim_allowed": settings.claim_allowed,
        "primary": primary,
        "arm_metrics": summaries,
        "per_seed_metrics": per_seed.to_dict(orient="records"),
        "contrasts": contrasts,
        "bootstrap": {
            "type": "outer model-seed / inner series-cluster paired bootstrap",
            "seed_level": "resampled with replacement",
            "series_level": "resampled with replacement independently within each selected seed",
            "resamples": settings.n_boot,
            "seed": BOOTSTRAP_SEED,
            "ci": "percentile 95%",
            "p_value": "two-sided finite-sample bootstrap tails",
        },
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_json_safe(value), ensure_ascii=False, indent=2, default=_json_default, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _fmt_block(block: Mapping[str, Any], metric: str) -> str:
    value = block[metric]
    return f"{value['mean']:.4f} ± {value['sd']:.4f}"


def render_report(result: Mapping[str, Any], protocol: Mapping[str, Any]) -> str:
    """Render a compact Markdown summary without inventing missing endpoints."""

    cohort = protocol.get("cohort", {})
    lines = [
        "# P1 A05 特征 / 顺序消融",
        "",
        f"> 状态：`{result['status']}`；同一 V4 `NOV_BLIND` cohort；"
        f"claim_allowed=`{result['claim_allowed']}`。",
        "",
        "## 预注册设计",
        "",
        f"- 矩阵：feature 3×order 2×schedule 4（fixed 4/8/12 + early-stop），"
        f"本次 materialised cells={protocol['matrix']['n_cells']}。",
        f"- seeds={protocol['budget']['seeds']}，max_train_tasks={protocol['budget']['max_train_tasks']}，"
        f"batch_size={BATCH_SIZE}，fixed checkpoints 共享 epoch_callback 轨迹。",
        f"- early-stop：max_epochs={EARLY_STOPPING_EPOCHS}，patience={PATIENCE}，"
        f"min_delta={MIN_DELTA}，监控 validation NLL 并恢复最佳权重。",
        f"- cohort：n={cohort.get('n_test', '—')}，series={cohort.get('n_series', '—')}，"
        f"sha256=`{cohort.get('cohort_sha256', '—')}`。",
        "",
        "## 主终点",
        "",
    ]
    primary = result["primary"]
    if "delta" in primary:
        lines.extend(
            [
                f"- micro Top-3，`full - context_only`，fixed order，{primary['schedule']}："
                f"Δ={primary['delta']:+.4f}，95% CI=[{primary['ci'][0]:+.4f}, {primary['ci'][1]:+.4f}]，"
                f"raw p={primary['p_value']:.4g}，Holm p={primary['holm_adjusted_p']:.4g}。",
                f"- 层级 bootstrap：outer seed / inner series，B={primary['n_boot']}，"
                f"seeds={primary['n_seeds']}，series={primary['n_series']}。",
                f"- 结论：{primary['conclusion']}。",
            ]
        )
    else:
        lines.append(f"- {primary.get('status', 'primary endpoint unavailable')}；不得作科学结论。")
    lines.extend(
        [
            "",
            "## 各 cell 指标（跨 seed 均值 ± 样本 SD）",
            "",
            "| cell | aggregation | Top-1 | Top-3 | NLL↓ | ECE↓ |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for block in result["arm_metrics"]:
        lines.append(
            f"| {block['arm_id']} | {block['aggregation']} | {_fmt_block(block, 'top1')} | "
            f"{_fmt_block(block, 'top3')} | {_fmt_block(block, 'nll')} | {_fmt_block(block, 'ece')} |"
        )
    for aggregation, title in (("micro", "Micro 主分析"), ("series_macro", "Series-macro 敏感性")):
        lines.extend(["", f"## {title}（schedule × aggregation 家族内 Holm）", "", "| schedule | contrast | metric | Δ | 95% CI | raw p | Holm p |", "| --- | --- | --- | ---: | --- | ---: | ---: |"])
        for row in result["contrasts"]:
            if row["aggregation"] != aggregation:
                continue
            lines.append(
                f"| {row['schedule']} | {row['contrast']} | {row['metric']} | {row['delta']:+.4f} | "
                f"[{row['ci'][0]:+.4f}, {row['ci'][1]:+.4f}] | {row['p_value']:.4g} | "
                f"{row['holm_adjusted_p']:.4g} |"
            )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "- 对比方向恒为 treatment − control；Top-1/Top-3 越高越好，NLL/ECE 越低越好。",
            "- ECE 为 10 个等宽 bin 的 top-class ECE；micro 在重抽样内重算，series-macro 先逐 series 重算再等权平均。",
            "- bootstrap 每次先抽 model seed，再在每个抽中的 seed 内独立抽整 series；同家族各 arm/metric 共用 draws。",
            "- smoke / override 只验证运行层与产物，不构成确认性证据。",
            "- 所有 cell 共用同一 V4 NOV_BLIND 留出队列与 8 个 series；这是机制消融，不是独立外部验证，不能替代 P2 未来窗复验。",
            "- `context_only` 只移除显式有序 prefix 与长度信号，pooled context 中的 step/pick 计数与角色聚合仍保留，不能解释为“完全无前缀信息”。",
            "- 指标衡量教练动作一致性与概率质量，不是胜率或线上因果增益。",
            "",
        ]
    )
    return "\n".join(lines)


def execute(
    settings: RunSettings,
    *,
    overwrite: bool = False,
    policy_factory: Callable[..., Any] = TransformerPolicy,
) -> dict[str, Any]:
    """Build the shared cohort, fit the matrix and write the complete archive."""

    out_dir = settings.out_dir
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"output directory is not empty: {out_dir}. Use a new --out-dir or explicit --overwrite."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    plan = build_plan(settings)
    bundle, train, val, cohort, data_audit = build_cohort(settings)
    protocol = {
        **plan,
        "dry_run": False,
        "would_train": True,
        "would_write": True,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "cohort": data_audit,
        "source_sha256": {
            "a05_ablation.py": _sha256_file(Path(__file__)),
            "transformer.py": _sha256_file(Path(__file__).with_name("..") / "methods" / "deep_learning" / "transformer.py"),
        },
        "git_provenance": _git_provenance(PROJECT_ROOT),
        "run_status": "running",
    }
    cohort.to_parquet(out_dir / "cohort.parquet", index=False)
    _write_json(out_dir / "protocol.json", protocol)
    print(
        f"[a05-ablation] cohort n_train={len(train)} n_val={len(val)} n_test={len(bundle.test)} "
        f"series={data_audit['n_series']} sha256={data_audit['cohort_sha256'][:12]}",
        flush=True,
    )
    runs: list[dict[str, Any]] = []
    try:
        long, runs = run_matrix(
            settings,
            train=train,
            val=val,
            test=list(bundle.test),
            out_dir=out_dir,
            policy_factory=policy_factory,
        )
        long.to_parquet(out_dir / "decision_metrics.parquet", index=False)
        result = analyze(long, settings)
        per_seed, _ = summarize_arm_metrics(long)
        per_seed.to_csv(out_dir / "metrics.csv", index=False, encoding="utf-8")
        pd.DataFrame(result["contrasts"]).to_csv(out_dir / "contrasts.csv", index=False, encoding="utf-8")
        _write_json(out_dir / "results.json", result)
        (out_dir / "report.md").write_text(render_report(result, protocol), encoding="utf-8")
        protocol["run_status"] = "ok"
        protocol["runtime_seconds"] = round(time.perf_counter() - started, 4)
        protocol["n_runs"] = len(runs)
        _write_json(out_dir / "runs.json", runs)
        _write_json(out_dir / "protocol.json", protocol)
        print(f"[a05-ablation] status={result['status']} runtime={protocol['runtime_seconds']:.2f}s out={out_dir}", flush=True)
        return result
    except Exception as exc:  # noqa: BLE001 - preserve a diagnosable failed archive
        protocol["run_status"] = "failed"
        protocol["failure_reason"] = f"{type(exc).__name__}: {exc}"
        protocol["runtime_seconds"] = round(time.perf_counter() - started, 4)
        protocol["n_runs"] = len(runs)
        _write_json(out_dir / "runs.json", runs)
        _write_json(out_dir / "protocol.json", protocol)
        raise


def reanalyze(settings: RunSettings) -> dict[str, Any]:
    """Recompute contrasts from archived decision metrics without any refitting.

    This exists to repair an analysis-only omission (cross-schedule epoch /
    early-stopping contrasts were filtered out).  It reads the already-frozen
    per-decision metrics, never touches model weights, and records a protocol
    note so the report is not mistaken for a fresh training run.
    """

    out_dir = settings.out_dir
    decisions_path = out_dir / "decision_metrics.parquet"
    protocol_path = out_dir / "protocol.json"
    if not decisions_path.is_file() or not protocol_path.is_file():
        raise FileNotFoundError("reanalyze needs archived decision_metrics.parquet and protocol.json")
    long = pd.read_parquet(decisions_path)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    expected_arms = {arm.arm_id for arm in make_arms(settings)}
    observed_arms = set(long["arm_id"].astype(str).unique())
    if observed_arms != expected_arms:
        raise ValueError(
            f"archived arms do not match settings: missing={sorted(expected_arms - observed_arms)}, "
            f"extra={sorted(observed_arms - expected_arms)}"
        )
    if set(long["seed"].astype(int).unique()) != set(settings.seeds):
        raise ValueError("archived seeds do not match settings")
    result = analyze(long, settings)
    per_seed, _ = summarize_arm_metrics(long)
    expected_rows = len(make_arms(settings)) * len(settings.seeds) * 880
    if len(long) != expected_rows:
        raise ValueError(f"archived decision rows {len(long)} != expected {expected_rows}")
    per_seed.to_csv(out_dir / "metrics.csv", index=False, encoding="utf-8")
    pd.DataFrame(result["contrasts"]).to_csv(out_dir / "contrasts.csv", index=False, encoding="utf-8")
    _write_json(out_dir / "results.json", result)
    (out_dir / "report.md").write_text(render_report(result, protocol), encoding="utf-8")
    protocol["analysis_recomputed_at"] = datetime.now(timezone.utc).isoformat()
    protocol["analysis_recompute_note"] = (
        "Cross-schedule epoch/early-stopping contrasts were omitted by an analysis-only "
        "availability filter. Contrasts were recomputed from the frozen per-decision "
        "metrics; no model was refitted and no prediction changed."
    )
    protocol["source_sha256_current"] = _sha256_file(Path(__file__))
    _write_json(protocol_path, protocol)
    print(
        f"[a05-ablation] reanalyzed n_contrasts={len(result['contrasts'])} "
        f"status={result['status']} out={out_dir}",
        flush=True,
    )
    return result


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="actually fit models and write reports")
    parser.add_argument("--reanalyze", action="store_true", help="recompute contrasts from archived decisions, no refit")
    parser.add_argument("--smoke", action="store_true", help="2000 train tasks, seed 42, reduced matrix")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--max-train-tasks", type=int, default=None)
    parser.add_argument("--n-boot", type=int, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="explicitly replace generated files in a non-empty output directory",
    )
    return parser.parse_args(argv)


def settings_from_args(args: argparse.Namespace) -> RunSettings:
    """Resolve smoke/full defaults; explicit overrides are non-confirmatory."""

    smoke = bool(args.smoke)
    if smoke:
        seeds = tuple(int(value) for value in (args.seeds or SMOKE_SEEDS))
        max_tasks = int(args.max_train_tasks if args.max_train_tasks is not None else SMOKE_MAX_TRAIN_TASKS)
        n_boot = int(args.n_boot if args.n_boot is not None else SMOKE_N_BOOT)
        features, orders, schedules = SMOKE_FEATURE_MODES, SMOKE_ORDERS, SMOKE_SCHEDULES
        out_dir = args.out_dir or (DEFAULT_OUT_DIR / "smoke")
    else:
        seeds = tuple(int(value) for value in (args.seeds or SEEDS))
        max_tasks = int(args.max_train_tasks if args.max_train_tasks is not None else DEFAULT_MAX_TRAIN_TASKS)
        n_boot = int(args.n_boot if args.n_boot is not None else DEFAULT_N_BOOT)
        features, orders, schedules = FEATURE_MODES, ORDERS, SCHEDULES
        out_dir = args.out_dir or DEFAULT_OUT_DIR
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("seeds must be distinct non-negative integers")
    if max_tasks < 1 or n_boot < 1:
        raise ValueError("max_train_tasks and n_boot must be positive")
    return RunSettings(seeds, max_tasks, n_boot, features, orders, schedules, smoke, Path(out_dir))


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    settings = settings_from_args(args)
    if args.reanalyze:
        reanalyze(settings)
        return 0
    if not args.run:
        print(json.dumps(build_plan(settings), ensure_ascii=False, indent=2, default=_json_default))
        return 0
    execute(settings, overwrite=bool(args.overwrite))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
