"""Paired comparison of two coach-prediction arms.

Decisions from the same ``series_id`` are correlated (fearless pool, score
momentum, shared opponents), so the paired difference is formed *within* a
series and whole series are resampled.  League is used only as a fallback when
a series id is missing, via ``kplbp.bench.stats.resolve_clusters``.
"""

from __future__ import annotations

from typing import Any, Sequence

from kplbp.bench.stats import (
    cluster_means,
    paired_cluster_bootstrap,
    resolve_clusters,
    sign_test,
)
from research.core.interfaces import Prediction

from .metrics import prediction_candidate_coverage, score_prediction


def _declared_policy(preds: Sequence[Prediction], label: str, warnings: list[str]) -> str:
    names = {str(p.candidate_policy) for p in preds}
    if len(names) == 1:
        return next(iter(names))
    warnings.append(f"arm {label} mixes candidate policies {sorted(names)}; using first")
    return str(preds[0].candidate_policy)


def paired_compare(
    preds_a: Sequence[Prediction],
    preds_b: Sequence[Prediction],
    tasks: Sequence[Any],
    *,
    metric: str = "top3",
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two prediction arms with a paired cluster bootstrap.

    ``delta`` is ``mean(a) - mean(b)`` over cluster means; ``ci`` is the
    percentile interval ``[lo, hi]``.  The ``sign_test`` is computed on the same
    per-cluster differences, so the two uncertainty statements agree on what
    constitutes one independent observation.
    """
    a = list(preds_a)
    b = list(preds_b)
    task_list = list(tasks)
    warnings: list[str] = []
    if not (len(a) == len(b) == len(task_list)):
        raise ValueError(
            f"preds_a/preds_b/tasks length mismatch: {len(a)}/{len(b)}/{len(task_list)}"
        )
    if not task_list:
        raise ValueError("paired_compare needs at least one decision")

    values_a: list[float] = []
    values_b: list[float] = []
    coverage_a: list[float] = []
    coverage_b: list[float] = []
    for pred_a, pred_b, task in zip(a, b, task_list):
        _, metrics_a = score_prediction(pred_a, task)
        _, metrics_b = score_prediction(pred_b, task)
        if metric not in metrics_a or metric not in metrics_b:
            raise ValueError(
                f"unknown metric={metric!r}; available={sorted(metrics_a)}"
            )
        values_a.append(metrics_a[metric])
        values_b.append(metrics_b[metric])
        coverage_a.append(prediction_candidate_coverage(pred_a, task))
        coverage_b.append(prediction_candidate_coverage(pred_b, task))

    clusters, cluster_kind = resolve_clusters(
        [t.series_id for t in task_list],
        [t.league_id for t in task_list],
    )
    result = paired_cluster_bootstrap(
        values_a,
        values_b,
        clusters,
        n_boot=n_boot,
        seed=seed,
    )
    means_a = cluster_means(values_a, clusters)
    means_b = cluster_means(values_b, clusters)
    keys = sorted(set(means_a) & set(means_b))
    diffs = [means_a[k] - means_b[k] for k in keys]

    result["sign_test"] = sign_test(diffs)
    result["metric"] = metric
    result["n"] = int(len(task_list))
    result["cluster_kind"] = cluster_kind
    result["candidate_policy_a"] = _declared_policy(a, "a", warnings)
    result["candidate_policy_b"] = _declared_policy(b, "b", warnings)
    result["coverage_a"] = float(sum(coverage_a) / len(coverage_a))
    result["coverage_b"] = float(sum(coverage_b) / len(coverage_b))
    result["warnings"] = warnings
    return result
