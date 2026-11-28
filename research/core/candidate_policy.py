"""Candidate-pool policy and coverage accounting.

Why this matters
----------------
The deployment selector historically scored only a Top-15 *union* candidate
pool.  A model that scores the full legal pool answers a harder question.
Reporting a single Top-3 number for both is unfair.  Every experiment must
therefore declare ``candidate_policy`` and report:

* ``candidate_coverage`` -- fraction of decisions where the coach's actual
  hero is inside the candidate set;
* full-pool Top-3 agreement (primary, comparable metric);
* restricted-pool Top-3 agreement (secondary, only when a restricted pool is
  used), computed after renormalising over the candidate set.

``full_legal_pool`` is the default for all Research Lab V1 baseline runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class CandidatePolicy:
    """Selects the allowed subset of an already-legal action set."""

    name: str

    def allowed(self, task: Any, probs: np.ndarray, hero_ids: Sequence[int]) -> np.ndarray:
        """Boolean mask (length = action space) of allowed actions."""
        mask = np.asarray(getattr(task, "legal_mask"), dtype=bool).copy()
        return mask


FULL_LEGAL_POOL = CandidatePolicy("full_legal_pool")


@dataclass(frozen=True)
class TopKPriorPolicy(CandidatePolicy):
    """Transparent proxy pool: top-``k`` heroes by the table's prior rate.

    This is *not* the deployment selector's learned Top-15 union; it exists so
    restricted-pool behaviour can be studied without a proprietary checkpoint.
    Any report using it must say so in ``candidate_policy``.
    """

    k: int = 15
    phase_field: str = "phase"

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("k must be positive")

    def allowed(self, task: Any, probs: np.ndarray, hero_ids: Sequence[int]) -> np.ndarray:
        legal = np.asarray(getattr(task, "legal_mask"), dtype=bool).copy()
        if int(legal.sum()) <= self.k:
            return legal
        prior = np.asarray(
            task.state.hero_table.meta_ban_rate
            if getattr(task, self.phase_field) == "ban"
            else task.state.hero_table.meta_pick_rate,
            dtype=np.float64,
        )
        scores = np.where(legal, prior, -np.inf)
        top = np.argsort(-scores, kind="stable")[: self.k]
        allowed = np.zeros_like(legal)
        allowed[top] = True
        return allowed


def make_top_k_prior_policy(k: int = 15) -> CandidatePolicy:
    return TopKPriorPolicy(name=f"top{k}_prior", k=k)


def restrict_to_candidates(probs: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Zero mass outside ``allowed`` and renormalise; legal support preserved."""
    probs = np.asarray(probs, dtype=np.float64)
    allowed = np.asarray(allowed, dtype=bool)
    out = np.where(allowed, np.clip(probs, 0.0, None), 0.0)
    total = float(out.sum())
    if total <= 0:
        out = allowed.astype(np.float64)
        total = float(out.sum())
    return out / total


def candidate_coverage(allowed: np.ndarray, expert_index: int) -> float:
    """1.0 when the coach label is inside the candidate set, else 0.0."""
    return float(bool(np.asarray(allowed, dtype=bool)[int(expert_index)]))
