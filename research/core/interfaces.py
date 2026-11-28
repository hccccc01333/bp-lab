"""Task-specific interfaces for the Algorithm Zoo.

The three interfaces are deliberately *different*: a coach-action predictor,
an outcome model and a search policy solve different problems.  We do not wrap
them into one "predictor" just to make the code look uniform (that would hide
the very differences a research lab exists to measure).

Contract for coach prediction (``BPPolicy``)::

    policy = TwoTower(...).fit(train_tasks, val_tasks)
    pred = policy.predict(task)        # task is a kplbp.bench.tasks.DecisionTask
    probs = to_prob_vector(pred, task)  # full-length legal-support distribution

``Prediction`` carries the candidate IDs, scores, ranking, inference latency
and the candidate policy name.  Every experiment record must state whether its
scores came from the full legal pool or a restricted candidate pool, otherwise
Top-3 agreement numbers are not comparable (see ``candidate_policy.py``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

ScoreKind = Literal["prob", "logit"]


@dataclass(frozen=True)
class Prediction:
    """A ranked, legal-action prediction for one BP decision.

    ``candidate_ids`` and ``scores`` have equal length and are sorted by
    descending score.  By default they cover the *entire legal action set*;
    a restricted candidate set is only allowed when ``candidate_policy`` says
    so and the runner records its coverage.
    """

    candidate_ids: tuple[int, ...]
    scores: tuple[float, ...]
    ranking: tuple[int, ...]
    latency_ms: float
    candidate_policy: str = "full_legal_pool"
    score_kind: ScoreKind = "prob"
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.candidate_ids) != len(self.scores):
            raise ValueError("candidate_ids and scores must have the same length")
        if len(self.candidate_ids) != len(self.ranking):
            raise ValueError("candidate_ids and ranking must have the same length")
        if not self.candidate_ids:
            raise ValueError("a prediction must contain at least one candidate")
        if self.score_kind not in ("prob", "logit"):
            raise ValueError(f"unsupported score_kind: {self.score_kind}")
        if any(not np.isfinite(s) for s in self.scores):
            raise ValueError("scores must be finite")

    @property
    def top_ids(self) -> tuple[int, ...]:
        return self.candidate_ids[:3]

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_ids": list(self.candidate_ids),
            "scores": list(self.scores),
            "ranking": list(self.ranking),
            "latency_ms": self.latency_ms,
            "candidate_policy": self.candidate_policy,
            "score_kind": self.score_kind,
            "meta": dict(self.meta),
        }


def to_prob_vector(
    pred: Prediction,
    hero_ids: Sequence[int] | Any,
    *,
    legal_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Materialise a full-length distribution over the hero action space.

    ``hero_ids`` may be a sequence of hero IDs, or any object exposing a
    ``hero_ids`` attribute (e.g. ``kplbp.bench.tasks.DecisionTask``).  Mass on
    non-candidate heroes is exactly zero.  Logit scores are softmaxed over the
    candidate set only.
    """
    ids = getattr(hero_ids, "hero_ids", hero_ids)
    ids = tuple(int(h) for h in ids)
    pos = {h: i for i, h in enumerate(ids)}
    out = np.zeros(len(ids), dtype=np.float64)
    scores = np.asarray(pred.scores, dtype=np.float64)
    if pred.score_kind == "prob":
        mass = np.clip(scores, 0.0, None)
        total = float(mass.sum())
        if total <= 0:
            out[[pos[h] for h in pred.candidate_ids if h in pos]] = 1.0 / len(pred.candidate_ids)
            return out
        mass = mass / total
    else:
        peak = float(scores.max())
        exp = np.exp(scores - peak)
        mass = exp / exp.sum()
    for hid, value in zip(pred.candidate_ids, mass):
        i = pos.get(int(hid))
        if i is not None:
            out[i] = float(value)
    if legal_mask is not None:
        mask = np.asarray(legal_mask, dtype=bool)
        if len(mask) != len(out):
            raise ValueError("legal_mask length does not match hero action space")
        out[~mask] = 0.0
    # Renormalise after dropping unknown / illegal candidates.
    total = float(out.sum())
    if total > 0:
        out /= total
    return out


def from_prob_vector(
    probs: np.ndarray,
    hero_ids: Sequence[int],
    mask: np.ndarray,
    *,
    latency_ms: float = 0.0,
    candidate_policy: str = "full_legal_pool",
    meta: dict[str, Any] | None = None,
) -> Prediction:
    """Convenience constructor from a legal-support probability vector."""
    probs = np.asarray(probs, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    ids = tuple(int(h) for h in hero_ids)
    legal = np.flatnonzero(mask)
    if len(legal) == 0:
        raise ValueError("empty legal set")
    order = legal[np.argsort(-probs[legal], kind="stable")]
    return Prediction(
        candidate_ids=tuple(ids[int(i)] for i in order),
        scores=tuple(float(probs[int(i)]) for i in order),
        ranking=tuple(range(1, len(order) + 1)),
        latency_ms=float(latency_ms),
        candidate_policy=candidate_policy,
        score_kind="prob",
        meta=meta or {},
    )


class BPPolicy(ABC):
    """Coach-action prediction: P(next hero | BP state).

    Implementations may be frequency tables, ranking models, two-tower
    retrievers, transformers, GNNs, RL policies or LLM agents.  What they all
    share is this interface and the obligation to respect the legal mask.
    """

    name: str = "unnamed_bp_policy"
    family: str = "unknown"

    @abstractmethod
    def fit(self, train_data: Sequence[Any], val_data: Sequence[Any] | None = None) -> "BPPolicy":
        """Fit on train decisions; val decisions may be used for early stopping."""
        ...

    @abstractmethod
    def predict(self, bp_state: Any) -> Prediction:
        """Predict a ranked legal-action distribution for ``bp_state``."""
        ...

    def save(self, path: str | Path) -> Path:
        """Persist fitted state. Stateless methods may write an empty marker."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")
        return p

    def load(self, path: str | Path) -> "BPPolicy":
        """Restore fitted state. Override when ``fit`` produced parameters."""
        if not Path(path).exists():
            raise FileNotFoundError(path)
        return self


class OutcomePredictor(ABC):
    """Match / series outcome modelling.  NOT a coach-action predictor."""

    name: str = "unnamed_outcome_predictor"

    @abstractmethod
    def fit(self, train_data: Sequence[Any], val_data: Sequence[Any] | None = None) -> "OutcomePredictor":
        ...

    @abstractmethod
    def predict_proba(self, lineup_state: Any) -> float:
        """P(blue wins) in [0, 1]."""
        ...

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")
        return p

    def load(self, path: str | Path) -> "OutcomePredictor":
        if not Path(path).exists():
            raise FileNotFoundError(path)
        return self


@dataclass(frozen=True)
class SearchResult:
    """Outcome of a multi-step search policy."""

    actions: tuple[int, ...]
    scores: tuple[float, ...]
    nodes_expanded: int
    latency_ms: float
    meta: dict[str, Any] = field(default_factory=dict)


class SearchPolicy(ABC):
    """Sequential search / game-tree policy (greedy, beam, MCTS, ILP, ...)."""

    name: str = "unnamed_search_policy"

    @abstractmethod
    def fit(self, train_data: Sequence[Any], val_data: Sequence[Any] | None = None) -> "SearchPolicy":
        ...

    @abstractmethod
    def search(self, state: Any, budget: int = 100) -> SearchResult:
        """Return an ordered action sequence under a fixed compute budget."""
        ...

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")
        return p

    def load(self, path: str | Path) -> "SearchPolicy":
        if not Path(path).exists():
            raise FileNotFoundError(path)
        return self
