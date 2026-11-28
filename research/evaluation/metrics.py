"""Policy evaluation over a fixed ``BenchmarkBundle`` split.

Every probability-based number is computed over the *legal action set only*:
``to_prob_vector`` restricts and renormalises a ``Prediction`` against
``task.legal_mask`` before ``kplbp.bench.metrics.score_decision`` sees it.
This module never reimplements those metrics; it orchestrates them and adds
candidate-pool accounting plus clustered uncertainty against a physically
constructed uniform-legal baseline.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from kplbp.bench.metrics import make_event, score_decision, summarize
from kplbp.bench.stats import (
    paired_cluster_bootstrap,
    resolve_clusters,
    wilson_ci,
)
from research.core.candidate_policy import (
    FULL_LEGAL_POOL,
    CandidatePolicy,
    candidate_coverage,
)
from research.core.interfaces import Prediction, to_prob_vector


def task_hero_ids(task: Any) -> tuple[int, ...]:
    """Return the action-space hero IDs for a ``DecisionTask``.

    ``interfaces.to_prob_vector`` documents a ``hero_ids`` attribute on
    ``DecisionTask``, but in this revision the action space lives on
    ``task.state.hero_table``.  Both spellings are supported here so the helper
    keeps working if the runtime adds the attribute later.
    """
    ids = getattr(task, "hero_ids", None)
    if ids is None:
        ids = task.state.hero_table.hero_ids
    return tuple(int(h) for h in ids)


def score_prediction(pred: Prediction, task: Any) -> tuple[np.ndarray, dict[str, float]]:
    """Materialise legal-support probabilities and score one decision."""
    probs = to_prob_vector(pred, task_hero_ids(task), legal_mask=task.legal_mask)
    metrics = score_decision(probs, task.legal_mask, task.expert_index, pred.latency_ms)
    return probs, metrics


def prediction_candidate_coverage(
    pred: Prediction,
    task: Any,
    allowed: np.ndarray | None = None,
) -> float:
    """Fraction of decisions whose coach label is in the scored candidate set.

    The effective candidate set is the intersection of the declared ``allowed``
    pool (when given) and the heroes actually listed in the ``Prediction``.
    That makes the number honest even when a caller declares ``full_legal_pool``
    but submits a truncated prediction.
    """
    ids = task_hero_ids(task)
    pos = {int(h): i for i, h in enumerate(ids)}
    pred_mask = np.zeros(len(ids), dtype=bool)
    for hid in pred.candidate_ids:
        j = pos.get(int(hid))
        if j is not None:
            pred_mask[j] = True
    effective = np.asarray(task.legal_mask, dtype=bool) & pred_mask
    if allowed is not None:
        effective = effective & np.asarray(allowed, dtype=bool)
    return candidate_coverage(effective, task.expert_index)


def _uniform_legal_top3(task: Any) -> float:
    """Top-3 score of a physically constructed uniform-over-legal policy."""
    mask = np.asarray(task.legal_mask, dtype=bool)
    n_legal = int(mask.sum())
    uniform = mask.astype(np.float64) / n_legal
    return float(score_decision(uniform, mask, task.expert_index, 0.0)["top3"])


def _empty_result(candidate_policy: CandidatePolicy, warnings: list[str]) -> dict[str, Any]:
    return {
        "n": 0,
        "top1": float("nan"),
        "top3": float("nan"),
        "top5": float("nan"),
        "nll": float("nan"),
        "brier": float("nan"),
        "ece": float("nan"),
        "latency_ms_mean": float("nan"),
        "candidate_coverage": float("nan"),
        "candidate_policy": candidate_policy.name,
        "per_phase": {},
        "per_league": {},
        "top3_cluster_ci": paired_cluster_bootstrap([], [], [], n_boot=0),
        "top3_wilson_ci": wilson_ci(0, 0),
        "n_series": 0,
        "n_leagues": 0,
        "illegal_mask_violations": 0.0,
        "legal_mass_error": float("nan"),
        "warnings": warnings,
    }


def evaluate_policy(
    predictions: Sequence[Prediction],
    tasks: Sequence[Any],
    *,
    candidate_policy: CandidatePolicy = FULL_LEGAL_POOL,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Score one policy's predictions against coach labels.

    The headline ``top3_cluster_ci`` is ``policy top3 - uniform-legal top3``,
    resampled by whole series (league fallback) so correlated decisions inside
    a series do not masquerade as independent evidence.

    Parameters
    ----------
    predictions:
        ``Prediction`` objects aligned 1:1 with ``tasks``.
    tasks:
        ``DecisionTask`` objects, normally ``bundle.eval_tasks``.
    candidate_policy:
        Declared candidate pool.  Its ``allowed`` mask is intersected with the
        prediction's own candidates for coverage reporting.
    n_boot, seed:
        Cluster-bootstrap settings; fixed seeds give identical intervals.
    """
    preds = list(predictions)
    task_list = list(tasks)
    warnings: list[str] = []
    if len(preds) != len(task_list):
        raise ValueError(
            f"predictions/tasks length mismatch: {len(preds)} != {len(task_list)}"
        )
    if not task_list:
        warnings.append("no decisions to evaluate")
        return _empty_result(candidate_policy, warnings)

    events: list[dict[str, Any]] = []
    coverage: list[float] = []
    policy_top3: list[float] = []
    uniform_top3: list[float] = []
    mass_errors: list[float] = []

    for pred, task in zip(preds, task_list):
        probs, per_decision = score_prediction(pred, task)
        allowed = candidate_policy.allowed(task, probs, task_hero_ids(task))
        coverage.append(prediction_candidate_coverage(pred, task, allowed))
        policy_top3.append(per_decision["top3"])
        uniform_top3.append(_uniform_legal_top3(task))
        mass_errors.append(per_decision["legal_mass_error"])
        if per_decision["illegal_mask_violations"] > 0:
            warnings.append(f"{task.decision_id}: prediction puts mass on illegal actions")
        if per_decision["legal_mass_error"] > 1e-6:
            warnings.append(f"{task.decision_id}: legal probability mass != 1")
        events.append(make_event("policy", task, per_decision))

    summary = summarize(events)
    overall = summary["overall"]["policy"]
    per_phase = {
        key.removeprefix("phase="): block["policy"]
        for key, block in summary["strata"].items()
        if key.startswith("phase=") and "policy" in block
    }
    per_league: dict[str, dict[str, float]] = {}
    for league in sorted({str(t.league_id) for t in task_list}):
        subset = [e for e, t in zip(events, task_list) if str(t.league_id) == league]
        sub = summarize(subset)["overall"]
        if "policy" in sub:
            per_league[league] = sub["policy"]

    clusters, cluster_kind = resolve_clusters(
        [t.series_id for t in task_list],
        [t.league_id for t in task_list],
    )
    ci = paired_cluster_bootstrap(
        policy_top3,
        uniform_top3,
        clusters,
        n_boot=n_boot,
        seed=seed,
    )
    ci["comparison"] = "policy_top3_vs_uniform_legal_top3"
    ci["cluster_kind"] = cluster_kind

    return {
        "n": int(len(task_list)),
        "top1": overall["top1"],
        "top3": overall["top3"],
        "top5": overall["top5"],
        "nll": overall["nll"],
        "brier": overall["brier"],
        "ece": overall["ece"],
        "latency_ms_mean": overall["latency_ms_mean"],
        "candidate_coverage": float(np.mean(coverage)),
        "candidate_policy": candidate_policy.name,
        "per_phase": per_phase,
        "per_league": per_league,
        "top3_cluster_ci": ci,
        "top3_wilson_ci": wilson_ci(int(round(sum(policy_top3))), len(policy_top3)),
        "n_series": summary["n_series"],
        "n_leagues": summary["n_leagues"],
        "illegal_mask_violations": overall["illegal_mask_violations"],
        "legal_mass_error": float(np.mean(mass_errors)),
        "warnings": warnings,
    }
