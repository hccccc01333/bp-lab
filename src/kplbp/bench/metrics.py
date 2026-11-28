"""Per-decision metrics and stratified summaries for the BP benchmark.

All probability-based metrics are computed **over the legal action set only**:
the algorithm contract guarantees zero mass elsewhere, and
``illegal_mask_violations`` counts any breach of that contract.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

EVENT_COLUMNS = (
    "algorithm", "decision_id", "series_id", "league_id", "split", "phase",
    "game_index", "hand_index", "bo", "ban_count", "side",
)

METRIC_COLUMNS = (
    "top1", "top3", "top5", "nll", "brier", "confidence", "entropy",
    "illegal_mask_violations", "legal_mass_error", "latency_ms",
)


def score_decision(
    probs: np.ndarray,
    mask: np.ndarray,
    expert_index: int,
    latency_ms: float,
) -> dict[str, float]:
    """Compute one decision's metrics from a legal-support probability vector."""
    probs = np.asarray(probs, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    legal = np.flatnonzero(mask)
    if len(legal) == 0:
        raise ValueError("empty legal set")
    if expert_index < 0 or expert_index >= len(probs) or not mask[expert_index]:
        raise ValueError("expert action is not legal")

    p_legal = probs[legal]
    p_expert = float(probs[expert_index])
    order = legal[np.argsort(-p_legal, kind="stable")]
    rank = int(np.flatnonzero(order == expert_index)[0])

    clipped = np.clip(p_legal, 1e-12, 1.0)
    entropy = float(-np.sum(p_legal * np.log(clipped)))
    return {
        "top1": float(rank == 0),
        "top3": float(rank < 3),
        "top5": float(rank < 5),
        "nll": float(-np.log(max(p_expert, 1e-12))),
        "brier": float(np.sum(p_legal ** 2) - 2.0 * p_expert + 1.0),
        "confidence": float(p_legal.max()),
        "entropy": entropy,
        "illegal_mask_violations": float(np.count_nonzero(probs[~mask] > 1e-12)),
        "legal_mass_error": float(abs(float(p_legal.sum()) - 1.0)),
        "latency_ms": float(latency_ms),
    }


def ece(conf: Sequence[float] | np.ndarray,
        correct: Sequence[float] | np.ndarray, bins: int = 10) -> float:
    """Top-class expected calibration error (equal-width confidence bins)."""
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if len(conf) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    out = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            out += float(m.mean()) * abs(float(conf[m].mean()) - float(correct[m].mean()))
    return float(out)


def make_event(algorithm: str, task: Any, metrics: Mapping[str, float]) -> dict[str, Any]:
    """Attach provenance/stratification fields to a scored decision."""
    row: dict[str, Any] = {
        "algorithm": algorithm,
        "decision_id": task.decision_id,
        "series_id": task.series_id,
        "league_id": task.league_id,
        "split": task.spec.split,
        "phase": task.phase,
        "game_index": task.game_index,
        "hand_index": task.hand_index,
        "bo": task.bo,
        "ban_count": task.ban_count,
        "side": task.side,
    }
    row.update({k: metrics[k] for k in METRIC_COLUMNS})
    return row


def to_frame(events: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(list(events), columns=(*EVENT_COLUMNS, *METRIC_COLUMNS))


_SUMMARY_FIELDS = (
    "n", "top1", "top3", "top5", "nll", "brier", "ece", "entropy",
    "illegal_mask_violations", "latency_ms_mean", "latency_ms_p95",
)


def _per_algorithm(group: pd.DataFrame, with_ece: bool = True) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for name, g in group.groupby("algorithm", sort=True):
        vals: dict[str, float] = {
            "n": float(len(g)),
            "top1": float(g["top1"].mean()),
            "top3": float(g["top3"].mean()),
            "top5": float(g["top5"].mean()),
            "nll": float(g["nll"].mean()),
            "brier": float(g["brier"].mean()),
            "ece": ece(g["confidence"], g["top1"]) if with_ece and len(g) else float("nan"),
            "entropy": float(g["entropy"].mean()),
            "illegal_mask_violations": float(g["illegal_mask_violations"].sum()),
            "latency_ms_mean": float(g["latency_ms"].mean()),
            "latency_ms_p95": float(g["latency_ms"].quantile(0.95)),
        }
        out[str(name)] = vals
    return out


def summarize(events: pd.DataFrame | Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Overall metrics plus strata by phase / game index / bo / hand / side."""
    df = events if isinstance(events, pd.DataFrame) else to_frame(events)
    if df.empty:
        return {"overall": {}, "strata": {}}
    strata: dict[str, Any] = {}
    for key in ("phase", "game_index", "bo", "hand_index", "side"):
        if key not in df.columns:
            continue
        for value, g in df.groupby(key, sort=True):
            strata[f"{key}={value}"] = _per_algorithm(g, with_ece=key in ("phase", "side"))
    return {
        "overall": _per_algorithm(df, with_ece=True),
        "strata": strata,
        "n_decisions": int(df["decision_id"].nunique()),
        "n_series": int(df["series_id"].nunique()),
        "n_leagues": int(df["league_id"].nunique()),
    }


def summary_frame(summary_obj: Mapping[str, Any]) -> pd.DataFrame:
    """Flatten ``summarize`` output into a CSV-friendly table."""
    rows: list[dict[str, Any]] = []
    for scope, block in (("overall", summary_obj.get("overall", {})),
                         *sorted(summary_obj.get("strata", {}).items())):
        for algo, vals in block.items():
            rows.append({"stratum": scope, "algorithm": algo, **vals})
    return pd.DataFrame(rows, columns=["stratum", "algorithm", *_SUMMARY_FIELDS])


def write_csv(frame: pd.DataFrame, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(p, index=False, encoding="utf-8")
    return p
