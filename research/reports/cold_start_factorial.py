"""Analyse and render the pre-registered P1 cold-start factorial.

Inputs are the archives written by :mod:`research.experiments.cold_start_factorial`.
The primary endpoint is micro Top-3 on true-cold decisions (currently hero 138)
for ``cold_only - matched_old_only``.  Uncertainty is a paired series-cluster
bootstrap, averaged over the fixed seeds 42--44.  Holm correction is applied
within each cohort x aggregation family of three contrasts x four metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from research.experiments.preflight import _ensure_project_src

_ensure_project_src()

from kplbp.bench.metrics import ece  # noqa: E402
from research.experiments.runner import _git_provenance  # noqa: E402
from research.experiments.cold_start_factorial import (  # noqa: E402
    ARM_SPECS,
    BASELINE_CUTOFF,
    CONTRASTS,
    DEFAULT_LAUNCH_DATES,
    LOWER_IS_BETTER,
    METRICS,
    MIN_COLD_DECISIONS,
    MIN_COLD_SERIES,
    PROJECT_ROOT,
    launch_dates_provenance,
)

DEFAULT_INPUT = PROJECT_ROOT / "reports" / "cold_start_factorial"
SCOPES = ("cold", "all")
AGGREGATIONS = ("micro", "macro")


def _predictions_to_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert archived probability predictions to aligned per-decision metrics."""

    required = {
        "decision_id",
        "series_id",
        "expert_hero_id",
        "candidate_ids",
        "scores",
        "candidate_policy",
        "score_kind",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"prediction archive missing columns {sorted(missing)}")
    if not frame["decision_id"].is_unique:
        raise ValueError("prediction archive has duplicate decision ids")
    if not set(frame["candidate_policy"].astype(str)) == {"full_legal_pool"}:
        raise ValueError("factorial requires full_legal_pool predictions")
    if not set(frame["score_kind"].astype(str)) == {"prob"}:
        raise ValueError("factorial requires probability scores")
    rows = []
    for row in frame.itertuples(index=False):
        ids = [int(value) for value in row.candidate_ids]
        scores = np.asarray(row.scores, dtype=np.float64)
        if len(ids) != len(scores) or not len(ids):
            raise ValueError(f"{row.decision_id}: candidate/score length mismatch")
        if not np.all(np.isfinite(scores)) or np.any(scores < 0):
            raise ValueError(f"{row.decision_id}: invalid probability scores")
        if np.any(np.diff(scores) > 1e-12):
            raise ValueError(
                f"{row.decision_id}: Prediction requires candidate_ids/scores in "
                "non-increasing score order"
            )
        if "ranking" in frame.columns:
            ranking = [int(value) for value in row.ranking]
            if ranking != list(range(1, len(ids) + 1)):
                raise ValueError(f"{row.decision_id}: ranking is not aligned with sorted candidates")
        if not np.isclose(float(scores.sum()), 1.0, atol=1e-8):
            raise ValueError(f"{row.decision_id}: scores do not sum to one")
        expert = int(row.expert_hero_id)
        if expert not in ids:
            raise ValueError(f"{row.decision_id}: expert hero absent from candidates")
        rank = ids.index(expert)
        rows.append(
            {
                "decision_id": str(row.decision_id),
                "series_id": str(row.series_id),
                "expert_hero_id": expert,
                "top1": float(rank == 0),
                "top3": float(rank < 3),
                "nll": float(-math.log(max(float(scores[rank]), 1e-12))),
                "confidence": float(scores.max()),
            }
        )
    return pd.DataFrame(rows)


def load_decision_metrics(input_dir: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load every arm/seed, validate cohort alignment, and return long metrics."""

    root = Path(input_dir)
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    cohort = pd.read_parquet(root / "cohort.parquet")
    required_cohort = {"decision_id", "series_id", "expert_hero_id", "is_cold"}
    if required_cohort - set(cohort.columns):
        raise ValueError(f"cohort archive missing columns {sorted(required_cohort - set(cohort.columns))}")
    if cohort.empty or not cohort["decision_id"].is_unique:
        raise ValueError("cohort archive is empty or has duplicate decision ids")
    if cohort[["decision_id", "series_id"]].isna().any().any():
        raise ValueError("cohort archive has missing decision/series ids")
    if not cohort["is_cold"].isin([0, 1]).all():
        raise ValueError("cohort is_cold must be binary 0/1")
    cohort_text = "\n".join(
        f"{row.decision_id}|{row.series_id}|{int(row.expert_hero_id)}"
        for row in cohort.itertuples(index=False)
    )
    cohort_hash = hashlib.sha256(cohort_text.encode("utf-8")).hexdigest()
    observed_cohort = {
        "n": int(len(cohort)),
        "n_cold": int(cohort["is_cold"].sum()),
        "n_cold_series": int(cohort.loc[cohort["is_cold"] == 1, "series_id"].nunique()),
        "n_series": int(cohort["series_id"].nunique()),
        "sha256": cohort_hash,
    }
    if protocol.get("cohort") != observed_cohort:
        raise ValueError(
            f"protocol cohort audit differs from cohort.parquet: "
            f"{protocol.get('cohort')} != {observed_cohort}"
        )
    design = protocol.get("design", {})
    cold_ids = {int(value) for value in design.get("cold_hero_ids", [])}
    if cold_ids and not np.array_equal(
        cohort["is_cold"].to_numpy(dtype=int),
        cohort["expert_hero_id"].isin(cold_ids).to_numpy(dtype=int),
    ):
        raise ValueError("cohort is_cold flags disagree with frozen cold hero ids")
    expected_ids = cohort["decision_id"].astype(str).tolist()
    seeds = [int(seed) for seed in protocol["seeds"]]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("protocol seeds must be non-empty and unique")
    available = set(protocol.get("design", {}).get("arms", {}))
    if not available:
        available = {
            str(spec["name"])
            for spec in ARM_SPECS
            if spec["confirmatory"] or protocol.get("status") != "smoke_non_confirmatory"
        }
    arm_names = [
        str(spec["name"])
        for spec in ARM_SPECS
        if str(spec["name"]) in available
        and (spec["confirmatory"] or str(spec["name"]) == "raw_full_extension")
    ]
    missing_confirmatory = {
        str(spec["name"]) for spec in ARM_SPECS if spec["confirmatory"]
    } - set(arm_names)
    if missing_confirmatory:
        raise ValueError(f"protocol is missing confirmatory arms {sorted(missing_confirmatory)}")
    runs_path = root / "runs.json"
    if not runs_path.is_file():
        raise FileNotFoundError(f"missing complete run metadata: {runs_path}")
    runs = json.loads(runs_path.read_text(encoding="utf-8"))
    if not isinstance(runs, list):
        raise ValueError("runs.json must contain a list of arm metadata records")
    run_pairs = [(str(row.get("arm")), int(row.get("seed", -1))) for row in runs]
    expected_pairs = [(arm, seed) for arm in arm_names for seed in seeds]
    if len(run_pairs) != len(set(run_pairs)) or set(run_pairs) != set(expected_pairs):
        raise ValueError("runs.json arm/seed coverage does not match protocol design")
    runs_by_pair = {pair: row for pair, row in zip(run_pairs, runs, strict=True)}
    frames = []
    for arm in arm_names:
        for seed in seeds:
            path = root / "arms" / arm / f"seed_{seed}" / "predictions.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"missing factorial predictions: {path}")
            metadata_path = path.parent / "metadata.json"
            if not metadata_path.is_file():
                raise FileNotFoundError(f"missing factorial metadata: {metadata_path}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            run_meta = runs_by_pair[(arm, seed)]
            audit = design.get("arms", {}).get(arm, {})
            expected_train = int(audit.get("n_tasks", metadata.get("n_train", -1)))
            expected_updates = int(
                audit.get("actual_updates_including_tail", metadata.get("actual_updates_including_tail", -1))
            )
            for label, record in (("metadata", metadata), ("runs.json", run_meta)):
                if record.get("arm") != arm or int(record.get("seed", -1)) != seed:
                    raise ValueError(f"{label} {arm} seed {seed}: arm/seed mismatch")
                if int(record.get("n_train", -1)) != expected_train:
                    raise ValueError(f"{label} {arm} seed {seed}: training budget mismatch")
                if int(record.get("n_test", -1)) != len(cohort):
                    raise ValueError(f"{label} {arm} seed {seed}: test cohort size mismatch")
                if int(record.get("actual_updates_including_tail", -1)) != expected_updates:
                    raise ValueError(f"{label} {arm} seed {seed}: optimizer update mismatch")
            raw = pd.read_parquet(path)
            metrics = _predictions_to_metrics(raw)
            if metrics["decision_id"].astype(str).tolist() != expected_ids:
                raise ValueError(f"{arm} seed {seed}: blind cohort order/content differs")
            merged = metrics.merge(
                cohort[["decision_id", "series_id", "expert_hero_id", "is_cold"]].rename(
                    columns={
                        "series_id": "cohort_series_id",
                        "expert_hero_id": "cohort_expert_hero_id",
                    }
                ),
                on="decision_id",
                how="left",
                validate="one_to_one",
            )
            if merged["is_cold"].isna().any():
                raise ValueError(f"{arm} seed {seed}: cohort join missed decisions")
            if not np.array_equal(
                merged["series_id"].astype(str).to_numpy(),
                merged["cohort_series_id"].astype(str).to_numpy(),
            ) or not np.array_equal(
                merged["expert_hero_id"].to_numpy(dtype=int),
                merged["cohort_expert_hero_id"].to_numpy(dtype=int),
            ):
                raise ValueError(f"{arm} seed {seed}: prediction labels/series differ from cohort")
            merged = merged.drop(columns=["cohort_series_id", "cohort_expert_hero_id"])
            merged["arm"] = arm
            merged["seed"] = int(seed)
            frames.append(merged)
    long = pd.concat(frames, ignore_index=True)
    return long, protocol


def _metric_value(frame: pd.DataFrame, metric: str, aggregation: str) -> float:
    if frame.empty:
        return float("nan")
    if aggregation == "micro":
        if metric == "ece":
            return float(ece(frame["confidence"].to_numpy(), frame["top1"].to_numpy(), bins=10))
        return float(frame[metric].mean())
    grouped = frame.groupby("series_id", sort=True)
    if metric == "ece":
        values = [
            float(ece(group["confidence"].to_numpy(), group["top1"].to_numpy(), bins=10))
            for _, group in grouped
        ]
    else:
        values = [float(group[metric].mean()) for _, group in grouped]
    return float(np.mean(values)) if values else float("nan")


def summarize_metrics(long: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Micro and series-macro metrics per arm/seed/scope plus cross-seed summaries."""

    rows: list[dict[str, Any]] = []
    for (arm, seed), full_frame in long.groupby(["arm", "seed"], sort=True):
        for scope in SCOPES:
            frame = full_frame if scope == "all" else full_frame.loc[full_frame["is_cold"] == 1]
            for aggregation in AGGREGATIONS:
                row: dict[str, Any] = {
                    "arm": str(arm),
                    "seed": int(seed),
                    "scope": scope,
                    "aggregation": aggregation,
                    "n": int(len(frame)),
                    "n_series": int(frame["series_id"].nunique()),
                }
                for metric in METRICS:
                    row[metric] = _metric_value(frame, metric, aggregation)
                rows.append(row)
    per_seed = pd.DataFrame(rows)
    summaries: list[dict[str, Any]] = []
    for (arm, scope, aggregation), frame in per_seed.groupby(
        ["arm", "scope", "aggregation"], sort=True
    ):
        summary: dict[str, Any] = {
            "arm": str(arm),
            "scope": str(scope),
            "aggregation": aggregation,
            "n": int(frame["n"].iloc[0]),
            "n_series": int(frame["n_series"].iloc[0]),
            "n_seeds": int(len(frame)),
        }
        for metric in METRICS:
            values = frame[metric].to_numpy(dtype=float)
            summary[metric] = {
                key: (float(value) if np.isfinite(value) else None)
                for key, value in {
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "min": float(values.min()),
                    "max": float(values.max()),
                }.items()
            }
        summaries.append(summary)
    return per_seed, summaries


def _scope_frame(long: pd.DataFrame, scope: str) -> pd.DataFrame:
    if scope == "all":
        return long
    return long.loc[long["is_cold"] == 1].copy()


def paired_series_bootstrap(
    long: pd.DataFrame,
    contrast: Mapping[str, str],
    metric: str,
    *,
    scope: str,
    aggregation: str,
    n_boot: int = 2_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired cluster bootstrap for the mean delta across fixed model seeds.

    Whole series are resampled with replacement.  The same series draws are used
    in every model seed and in both arms, preserving decision/seed pairing.  For
    micro ECE, ECE is recomputed inside each resample; it is not treated as an
    additive per-decision loss.
    """

    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}")
    if scope not in SCOPES or aggregation not in AGGREGATIONS:
        raise ValueError("unknown scope/aggregation")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    scoped = _scope_frame(long, scope)
    treatment, control = str(contrast["treatment"]), str(contrast["control"])
    seeds = sorted(int(value) for value in scoped["seed"].unique())
    if not seeds:
        return {
            "contrast": str(contrast["name"]),
            "metric": metric,
            "scope": scope,
            "aggregation": aggregation,
            "delta": None,
            "ci": [None, None],
            "p_value": None,
            "status": "insufficient_series_for_cluster_bootstrap",
            "n_boot": int(n_boot),
            "n_series": 0,
            "n": 0,
            "n_seeds": 0,
            "bootstrap": False,
            "favorable_direction": False,
            "per_seed": [],
        }
    per_seed: list[dict[str, Any]] = []
    cluster_keys: list[str] | None = None
    for model_seed in seeds:
        a = scoped[(scoped["arm"] == treatment) & (scoped["seed"] == model_seed)]
        b = scoped[(scoped["arm"] == control) & (scoped["seed"] == model_seed)]
        if a["decision_id"].astype(str).tolist() != b["decision_id"].astype(str).tolist():
            raise ValueError(f"seed {model_seed}: paired arms are not decision-aligned")
        keys = sorted(str(value) for value in a["series_id"].unique())
        if cluster_keys is None:
            cluster_keys = keys
        elif keys != cluster_keys:
            raise ValueError("series clusters differ across model seeds")
        per_seed.append(
            {
                "seed": model_seed,
                "a": a,
                "b": b,
                "point": _metric_value(a, metric, aggregation)
                - _metric_value(b, metric, aggregation),
                "n": int(len(a)),
                "n_series": int(len(keys)),
            }
        )
    assert cluster_keys is not None
    k = len(cluster_keys)
    if k < 2:
        point = float(np.mean([row["point"] for row in per_seed]))
        return {
            "contrast": str(contrast["name"]),
            "metric": metric,
            "scope": scope,
            "aggregation": aggregation,
            "delta": point if np.isfinite(point) else None,
            "ci": [None, None],
            "p_value": None,
            "status": "insufficient_series_for_cluster_bootstrap",
            "n_boot": int(n_boot),
            "n_series": int(k),
            "n": int(per_seed[0]["n"]),
            "n_seeds": int(len(seeds)),
            "bootstrap": False,
            "favorable_direction": bool(
                np.isfinite(point)
                and (
                    point < 0
                    if metric in LOWER_IS_BETTER
                    else point > 0
                )
            ),
            "per_seed": [
                {
                    "seed": row["seed"],
                    "delta": float(row["point"]) if np.isfinite(row["point"]) else None,
                    "n": row["n"],
                }
                for row in per_seed
            ],
        }

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(n_boot, k))
    boot_deltas = np.zeros(n_boot, dtype=np.float64)
    for row in per_seed:
        a, b = row["a"], row["b"]
        series_a = a["series_id"].astype(str).to_numpy()
        series_b = b["series_id"].astype(str).to_numpy()
        if not np.array_equal(series_a, series_b):
            raise ValueError(
                f"seed {row['seed']}: paired arms have different series alignment"
            )
        index_by_series = {key: np.flatnonzero(series_a == key) for key in cluster_keys}
        if aggregation == "macro":
            vals_a = np.asarray(
                [_metric_value(a.iloc[index_by_series[key]], metric, "micro") for key in cluster_keys]
            )
            vals_b = np.asarray(
                [_metric_value(b.iloc[index_by_series[key]], metric, "micro") for key in cluster_keys]
            )
            boot_deltas += (vals_a[draws] - vals_b[draws]).mean(axis=1)
        elif metric != "ece":
            sums_a = np.asarray([a.iloc[index_by_series[key]][metric].sum() for key in cluster_keys])
            sums_b = np.asarray([b.iloc[index_by_series[key]][metric].sum() for key in cluster_keys])
            counts = np.asarray([len(index_by_series[key]) for key in cluster_keys], dtype=float)
            sampled_counts = counts[draws].sum(axis=1)
            boot_deltas += sums_a[draws].sum(axis=1) / sampled_counts
            boot_deltas -= sums_b[draws].sum(axis=1) / sampled_counts
        else:
            conf_a = a["confidence"].to_numpy(dtype=float)
            conf_b = b["confidence"].to_numpy(dtype=float)
            corr_a = a["top1"].to_numpy(dtype=float)
            corr_b = b["top1"].to_numpy(dtype=float)
            for draw_idx, selected in enumerate(draws):
                idx = np.concatenate([index_by_series[cluster_keys[int(i)]] for i in selected])
                boot_deltas[draw_idx] += float(ece(conf_a[idx], corr_a[idx], bins=10))
                boot_deltas[draw_idx] -= float(ece(conf_b[idx], corr_b[idx], bins=10))
    boot_deltas /= len(per_seed)
    point = float(np.mean([row["point"] for row in per_seed]))
    lo, hi = np.quantile(boot_deltas, [0.025, 0.975])
    # Pre-registered finite-sample bootstrap p-value: two one-sided tails with
    # the (count + 1) / (B + 1) correction, capped at one.
    lower = (1 + int(np.sum(boot_deltas <= 0))) / (n_boot + 1)
    upper = (1 + int(np.sum(boot_deltas >= 0))) / (n_boot + 1)
    p_value = float(min(1.0, 2.0 * min(lower, upper)))
    return {
        "contrast": str(contrast["name"]),
        "treatment": treatment,
        "control": control,
        "role": str(contrast.get("role", "secondary")),
        "metric": metric,
        "scope": scope,
        "aggregation": aggregation,
        "delta": point,
        "ci": [float(lo), float(hi)],
        "p_value": p_value,
        "p_value_method": "two-sided paired series-cluster bootstrap, (count+1)/(B+1)",
        "n_boot": int(n_boot),
        "bootstrap_seed": int(seed),
        "n_series": int(k),
        "n": int(per_seed[0]["n"]),
        "n_seeds": int(len(seeds)),
        "bootstrap": True,
        "favorable_direction": bool(point < 0 if metric in LOWER_IS_BETTER else point > 0),
        "per_seed": [
            {
                "seed": row["seed"],
                "delta": float(row["point"]),
                "n": int(row["n"]),
                "n_series": int(row["n_series"]),
            }
            for row in per_seed
        ],
    }


def holm_adjust(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Holm step-down adjustment within one explicitly supplied family."""

    out = [dict(record) for record in records]
    valid = sorted(
        (
            row
            for row in out
            if row.get("p_value") is not None
            and np.isfinite(float(row["p_value"]))
        ),
        key=lambda row: float(row["p_value"]),
    )
    previous = 0.0
    m = len(out)
    for rank, row in enumerate(valid):
        adjusted = min(1.0, max(previous, (m - rank) * float(row["p_value"])))
        row["holm_adjusted_p"] = float(adjusted)
        row["holm_family_size"] = int(m)
        row["holm_significant_0_05"] = bool(adjusted < 0.05)
        previous = adjusted
    for row in out:
        if "holm_adjusted_p" not in row:
            row["holm_adjusted_p"] = None
            row["holm_family_size"] = int(m)
            row["holm_significant_0_05"] = False
    return out


def _json_safe(value: Any) -> Any:
    """Convert numpy scalars and non-finite floats to strict JSON values."""

    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def analyze(
    input_dir: str | Path = DEFAULT_INPUT,
    *,
    n_boot: int | None = None,
    write: bool = False,
) -> dict[str, Any]:
    """Compute all endpoints, contrasts, bootstrap CIs and Holm families."""

    root = Path(input_dir)
    long, protocol = load_decision_metrics(root)
    resolved_n_boot = int(protocol.get("n_boot", 2_000) if n_boot is None else n_boot)
    if resolved_n_boot < 1:
        raise ValueError("n_boot must be positive")
    per_seed, summaries = summarize_metrics(long)
    records: list[dict[str, Any]] = []
    for scope in SCOPES:
        for aggregation in AGGREGATIONS:
            family = [
                paired_series_bootstrap(
                    long,
                    contrast,
                    metric,
                    scope=scope,
                    aggregation=aggregation,
                    n_boot=resolved_n_boot,
                    seed=42,
                )
                for contrast in CONTRASTS
                for metric in METRICS
            ]
            records.extend(holm_adjust(family))
    primary = next(
        row
        for row in records
        if row["scope"] == "cold"
        and row["aggregation"] == "micro"
        and row["contrast"] == "cold_only_minus_matched_old_only"
        and row["metric"] == "top3"
    )
    first_seed = int(long["seed"].min())
    cohort_rows = long[(long["seed"] == first_seed) & (long["arm"] == "baseline")]
    n_cold = int(cohort_rows["is_cold"].sum())
    n_cold_series = int(cohort_rows.loc[cohort_rows["is_cold"] == 1, "series_id"].nunique())
    underpowered = n_cold < MIN_COLD_DECISIONS or n_cold_series < MIN_COLD_SERIES
    analysis_n_boot_override = n_boot is not None and resolved_n_boot != int(protocol.get("n_boot", resolved_n_boot))
    non_confirmatory = protocol.get("status") != "pre_registered" or analysis_n_boot_override
    primary["analysis_n_boot_override"] = bool(analysis_n_boot_override)
    primary["underpowered"] = bool(underpowered)
    primary["minimum_cold_decisions"] = MIN_COLD_DECISIONS
    primary["minimum_cold_series"] = MIN_COLD_SERIES
    primary["claim_allowed"] = bool(not underpowered and not non_confirmatory)
    if underpowered:
        primary["conclusion"] = (
            f"underpowered: cold subset has n={n_cold} decisions across {n_cold_series} series; "
            f"pre-registered minima are n>={MIN_COLD_DECISIONS} and "
            f"series>={MIN_COLD_SERIES}. Report the estimate/CI, but do not claim "
            "'no mechanism' or a confirmatory effect."
        )
    elif non_confirmatory:
        primary["conclusion"] = (
            "non-confirmatory smoke/override run: artifacts validate the pipeline only; "
            "no confirmatory scientific claim is permitted."
        )
    elif primary["holm_significant_0_05"] and primary["favorable_direction"]:
        primary["conclusion"] = "supports a cold-label exposure effect on cold-subset micro Top-3"
    else:
        primary["conclusion"] = "no confirmatory evidence at Holm-adjusted alpha 0.05"

    design = protocol.get("design", {})
    arm_audits = design.get("arms", {})
    first_audit = next(iter(arm_audits.values()), {})
    raw_audit = arm_audits.get("raw_full_extension")
    run_config = {
        "seeds": [int(seed) for seed in protocol.get("seeds", [])],
        "budget": int(design.get("budget", first_audit.get("n_tasks", 0))),
        "batch_size": int(protocol.get("batch_size", first_audit.get("batch_size", 0))),
        "epochs": int(protocol.get("epochs", first_audit.get("epochs", 0))),
        "actual_updates": int(
            design.get(
                "shared_actual_updates_including_tail",
                first_audit.get("actual_updates_including_tail", 0),
            )
        ),
        "floor_updates": int(
            design.get(
                "shared_full_updates_floor_ignoring_tail",
                first_audit.get("full_updates_floor_ignoring_tail", 0),
            )
        ),
        "replacement_slots": int(design.get("replacement_slots", 0)),
        "cold_extension_labels_c": int(design.get("cold_extension_labels_c", 0)),
        "n_boot": int(primary["n_boot"]),
        "arm_budgets": {
            name: {
                "n_tasks": int(audit.get("n_tasks", 0)),
                "actual_updates": int(audit.get("actual_updates_including_tail", 0)),
                "repeated_slots": int(audit.get("repeat", {}).get("n_repeated_slots", 0)),
                "confirmatory": bool(audit.get("confirmatory", False)),
            }
            for name, audit in arm_audits.items()
        },
        "raw_full": (
            {
                "n_tasks": int(raw_audit.get("n_tasks", 0)),
                "actual_updates": int(raw_audit.get("actual_updates_including_tail", 0)),
            }
            if raw_audit
            else None
        ),
    }
    result = {
        "protocol_status": protocol.get("status"),
        "cohort": protocol.get("cohort", {}),
        "run_config": run_config,
        "primary": primary,
        "arm_metrics": summaries,
        "per_seed_metrics": _json_safe(per_seed.to_dict(orient="records")),
        "contrasts": records,
        "descriptive_raw_full_excluded_from_holm": True,
    }
    if write:
        root.mkdir(parents=True, exist_ok=True)
        provenance = protocol.setdefault("data_provenance", {}).get("launch_dates")
        if isinstance(provenance, str):
            launch_path = provenance
        elif isinstance(provenance, Mapping):
            launch_path = provenance.get("path")
        else:
            launch_path = None
        refreshed_launch = launch_dates_provenance(
            launch_path or DEFAULT_LAUNCH_DATES,
            cutoff=str(protocol.get("baseline_cutoff_exclusive", BASELINE_CUTOFF)),
        )
        if isinstance(provenance, Mapping) and provenance:
            for key in ("path", "sha256", "as_of", "cutoff"):
                if key in provenance and provenance[key] != refreshed_launch.get(key):
                    raise ValueError(
                        f"frozen launch-date provenance drift for {key}: "
                        f"{provenance[key]!r} != {refreshed_launch.get(key)!r}"
                    )
        protocol["data_provenance"]["launch_dates"] = refreshed_launch
        protocol["arm_specs"] = list(ARM_SPECS)
        git_snapshot = protocol.get("git_provenance")
        if not git_snapshot:
            git_snapshot = _git_provenance()
            protocol["git_provenance"] = git_snapshot
            protocol["git_provenance_capture"] = "post_run"
            protocol["git_provenance_note"] = (
                "Snapshot captured after model fits because this execute predates "
                "provenance instrumentation. Post-start edits were limited to "
                "reporting, labels and provenance helpers; fit_and_archive and "
                "model hyperparameters were unchanged."
            )
        else:
            protocol.setdefault("git_provenance_capture", "pre_run")
        for arm in run_config["arm_budgets"]:
            for seed in run_config["seeds"]:
                metadata_path = root / "arms" / arm / f"seed_{seed}" / "metadata.json"
                if not metadata_path.is_file():
                    continue
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if not metadata.get("git_provenance"):
                    metadata["git_provenance"] = git_snapshot
                    metadata["git_provenance_capture"] = protocol["git_provenance_capture"]
                    if protocol.get("git_provenance_note"):
                        metadata["git_provenance_note"] = protocol["git_provenance_note"]
                    metadata_path.write_text(
                        json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + "\n",
                        encoding="utf-8",
                    )
        runs_path = root / "runs.json"
        if runs_path.is_file():
            runs = json.loads(runs_path.read_text(encoding="utf-8"))
            for metadata in runs:
                if not metadata.get("git_provenance"):
                    metadata["git_provenance"] = git_snapshot
                    metadata["git_provenance_capture"] = protocol["git_provenance_capture"]
            runs_path.write_text(
                json.dumps(runs, ensure_ascii=False, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
        (root / "protocol.json").write_text(
            json.dumps(protocol, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        (root / "results.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        per_seed.to_csv(root / "metrics.csv", index=False, encoding="utf-8")
        pd.DataFrame(records).to_csv(root / "contrasts.csv", index=False, encoding="utf-8")
        long.to_parquet(root / "decision_metrics.parquet", index=False)
        (root / "report.md").write_text(render(result), encoding="utf-8")
    return result


def _fmt_metric(block: Mapping[str, Any], metric: str) -> str:
    value = block[metric]
    if isinstance(value, Mapping):
        mean, sd = value.get("mean"), value.get("sd")
        if mean is None or sd is None:
            return "NA"
        return f"{mean:.4f} ± {sd:.4f}"
    return "NA" if value is None else f"{float(value):.4f}"


def _fmt_signed(value: Any) -> str:
    return "NA" if value is None or not np.isfinite(float(value)) else f"{float(value):+.4f}"


def _fmt_ci(values: Sequence[Any]) -> str:
    return f"[{_fmt_signed(values[0])}, {_fmt_signed(values[1])}]"


def _fmt_p(value: Any) -> str:
    return "NA" if value is None or not np.isfinite(float(value)) else f"{float(value):.4g}"


def render(result: Mapping[str, Any]) -> str:
    """Render a compact Chinese Markdown report with explicit power caveats."""

    cohort = result.get("cohort", {})
    primary = result["primary"]
    cfg = result.get("run_config", {})
    seeds_label = ", ".join(str(seed) for seed in cfg.get("seeds", [])) or "—"
    raw_full = cfg.get("raw_full")
    raw_line = (
        f"- raw full-extension（{raw_full['n_tasks']:,} tasks / "
        f"{raw_full['actual_updates']:,} updates）仅描述性敏感性，"
        "不进入确认性对比或 Holm 家族。"
        if raw_full
        else "- 本次 smoke/override 未运行 raw full-extension 描述性臂。"
    )
    lines = [
        "# P1 冷启动因子拆分",
        "",
        f"> 状态：`{result.get('protocol_status', 'unknown')}`；同一 2026-11 盲测 cohort。",
        "",
        "## 预注册与预算",
        "",
        "- 真正 cold：当前动作空间内，独立 `day` 精度上线日期**严格晚于 2026-09-01**，"
        "且置信度 ≥ 0.5；当前仅 hero 138。缺失日期、`first_year`、proxy first-use 均不算。",
        f"- 五臂共同预算：{cfg.get('budget', 0):,} tasks、batch={cfg.get('batch_size', 0)}、"
        f"{cfg.get('epochs', 0)} epochs、实际 {cfg.get('actual_updates', 0):,} optimizer updates"
        f"（含尾批；floor={cfg.get('floor_updates', 0):,} 仅辅助）。固定 canonical 顺序、"
        f"`shuffle_train=False`、seeds {seeds_label}。",
        f"- recent-upweight 删最老 {cfg.get('replacement_slots', 0):,} 个任务，并把已存在的"
        f"最新 {cfg.get('replacement_slots', 0):,} 个任务重复一次（不是独立新增近期标签）；"
        f"cold-only / matched-old-only 各增补 c={cfg.get('cold_extension_labels_c', 0)} 个"
        "extension 标签任务并裁最老 c 个非目标任务；full-extension 分层抽样到共同预算。",
        raw_line,
        "",
        "## Cohort 与功效",
        "",
        f"- 全 cohort：n={cohort.get('n', '—')}，series={cohort.get('n_series', '—')}。",
        f"- 真正 cold 子集：n={cohort.get('n_cold', '—')}，series={cohort.get('n_cold_series', '—')}。",
        f"- 预注册最小门槛：n≥{MIN_COLD_DECISIONS} 且 series≥{MIN_COLD_SERIES}。",
        "",
        f"**主比较结论：{primary['conclusion']}**",
        "",
        "## 主终点：cold 子集 micro Top-3",
        "",
        f"- `cold_only − matched_old_only`：Δ={_fmt_signed(primary['delta'])}，"
        f"95% series-cluster bootstrap CI={_fmt_ci(primary['ci'])}，"
        f"raw p={_fmt_p(primary['p_value'])}，Holm p={_fmt_p(primary['holm_adjusted_p'])}。",
        f"- n={primary['n']}，series={primary['n_series']}，seeds={primary['n_seeds']}，"
        f"bootstrap={primary['n_boot']}。",
        "",
        "## 各臂指标（跨 seed 均值 ± 样本 SD）",
        "",
    ]
    for scope, scope_label in (("all", "全 cohort micro"), ("cold", "cold 子集 micro")):
        lines += [
            f"### {scope_label}",
            "",
            "| arm | n | Top-3 | Top-1 | NLL↓ | ECE↓ |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for block in result["arm_metrics"]:
            if block["scope"] != scope or block["aggregation"] != "micro":
                continue
            lines.append(
                f"| {block['arm']} | {block['n']} | {_fmt_metric(block, 'top3')} | "
                f"{_fmt_metric(block, 'top1')} | {_fmt_metric(block, 'nll')} | "
                f"{_fmt_metric(block, 'ece')} |"
            )
        lines.append("")
    lines += [
        "## 确认性对比（micro；各 cohort 家族内 Holm）",
        "",
        "| scope | contrast | metric | Δ | 95% CI | raw p | Holm p | 方向有利 |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | --- |",
    ]
    for row in result["contrasts"]:
        if row["aggregation"] != "micro":
            continue
        lines.append(
            f"| {row['scope']} | {row['contrast']} | {row['metric']} | {_fmt_signed(row['delta'])} | "
            f"{_fmt_ci(row['ci'])} | {_fmt_p(row['p_value'])} | "
            f"{_fmt_p(row['holm_adjusted_p'])} | {'是' if row['favorable_direction'] else '否'} |"
        )
    lines += [
        "",
        "## Series-macro 敏感性",
        "",
        "每个 series 先计算指标，再对 series 等权平均；ECE 先在 series 内按 10 个等宽 bin"
        "计算，再 macro 平均。Holm 家族与 micro 分开。",
        "",
        "| scope | contrast | metric | Δ | 95% CI | raw p | Holm p |",
        "| --- | --- | --- | ---: | --- | ---: | ---: |",
    ]
    for row in result["contrasts"]:
        if row["aggregation"] != "macro":
            continue
        lines.append(
            f"| {row['scope']} | {row['contrast']} | {row['metric']} | {_fmt_signed(row['delta'])} | "
            f"{_fmt_ci(row['ci'])} | {_fmt_p(row['p_value'])} | {_fmt_p(row['holm_adjusted_p'])} |"
        )
    lines += [
        "",
        "## 解释边界",
        "",
        "- Top-3 / Top-1 越高越好；NLL / ECE 越低越好。对比方向始终是 treatment − control。",
        "- bootstrap 每次对整 series 有放回抽样，各 seed 使用同一组 series draws，"
        "再对固定 seed 的 delta 取均值。",
        "- ECE 的 bootstrap 在重抽样内重新计算，不把 ECE 当逐决策可加损失。",
        "- 若 cold 子集未达到预注册最小 n/series，只能报告 underpowered 与 CI，"
        "不得把不显著解释成“无机制”。",
        "- 本实验度量教练动作一致性/概率质量，不是胜率或线上因果增益。",
        "- 不读取、不拟合 A01；避免依赖正在修复的 runner baseline fallback。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--n-boot", type=int, default=None)
    parser.add_argument("--write", action="store_true", help="write results/report artifacts")
    args = parser.parse_args(argv)
    result = analyze(args.input, n_boot=args.n_boot, write=args.write)
    print(render(result))
    if not args.write:
        print("\nReport dry-run: nothing was written. Add --write to update the archive report.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
