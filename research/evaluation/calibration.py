"""Top-class calibration report for coach predictions.

The top class is the highest-probability legal hero; ``correct`` is the
``top1`` bit from ``kplbp.bench.metrics.score_decision``.  The aggregate ECE is
delegated to ``kplbp.bench.metrics.ece`` so the number matches the one in
``evaluate_policy``; the reliability bins are the same equal-width bins spelled
out for plotting and diagnosis.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from kplbp.bench.metrics import ece
from research.core.interfaces import Prediction

from .metrics import score_prediction


def calibration_report(
    predictions: Sequence[Prediction],
    tasks: Sequence[Any],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Return top-class ECE plus per-bin reliability statistics.

    Parameters
    ----------
    predictions, tasks:
        Aligned ``Prediction`` / ``DecisionTask`` sequences.
    n_bins:
        Number of equal-width confidence bins (default 10).
    """
    preds = list(predictions)
    task_list = list(tasks)
    warnings: list[str] = []
    if len(preds) != len(task_list):
        raise ValueError(
            f"predictions/tasks length mismatch: {len(preds)} != {len(task_list)}"
        )
    if n_bins < 1:
        raise ValueError("n_bins must be positive")

    confidence: list[float] = []
    correct: list[float] = []
    for pred, task in zip(preds, task_list):
        _, metrics = score_prediction(pred, task)
        confidence.append(metrics["confidence"])
        correct.append(metrics["top1"])

    if not confidence:
        warnings.append("no decisions to calibrate")
        return {
            "n": 0,
            "ece": float("nan"),
            "top_class_ece": float("nan"),
            "mean_confidence": float("nan"),
            "mean_accuracy": float("nan"),
            "n_bins": n_bins,
            "bins": [],
            "warnings": warnings,
        }

    conf = np.asarray(confidence, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        member = idx == b
        count = int(member.sum())
        if count:
            mean_conf = float(conf[member].mean())
            accuracy = float(corr[member].mean())
            bins.append({
                "bin": b,
                "lower": float(edges[b]),
                "upper": float(edges[b + 1]),
                "count": count,
                "mean_confidence": mean_conf,
                "empirical_accuracy": accuracy,
                "gap": abs(mean_conf - accuracy),
            })
        else:
            bins.append({
                "bin": b,
                "lower": float(edges[b]),
                "upper": float(edges[b + 1]),
                "count": 0,
                "mean_confidence": None,
                "empirical_accuracy": None,
                "gap": None,
            })

    value = float(ece(conf, corr, bins=n_bins))
    return {
        "n": int(len(conf)),
        "ece": value,
        "top_class_ece": value,
        "mean_confidence": float(conf.mean()),
        "mean_accuracy": float(corr.mean()),
        "n_bins": n_bins,
        "bins": bins,
        "warnings": warnings,
    }
