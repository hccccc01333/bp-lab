"""Layer 3 — opponent next-move prediction and response distribution.

The existing production opponent pool (:mod:`kplbp.rl.opponents`) samples a
single action but exposes no probability distribution.  This module adds the
missing probability API without changing those callers:

    model = OpponentResponseModel(hero_ids).fit(logged_decisions)
    p = model.predict(obs)                 # (H,) normalised, legal-only
    dist_opponent = DistributionOpponent(model)
    action = dist_opponent.act(obs, rng)   # drop-in for self-play opponents

The estimate is a smoothed conditional frequency by (action type, draft
progress) blended with the visible meta prior and role need.  It is a
*behavioural* model of coach-like actions, not a win-rate model and not a
learned equilibrium policy; see ``docs/bench_p3_opponent.md`` for the related
surrogate benchmark and its caveats.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from ..env.draft import DraftObservation

N_BUCKETS = 6
BUCKET_SIZE = 4  # draft steps per progress bucket (20-step KPL sequence)


@dataclass
class ResponseConfig:
    alpha: float = 1.0           # Laplace smoothing of conditional counts
    meta_weight: float = 1.5     # logit weight of visible pick/ban meta rate
    role_weight: float = 0.8     # logit weight of missing role coverage
    temperature: float = 1.0


class OpponentResponseModel:
    """Conditional-frequency response distribution over the hero action space."""

    def __init__(self, hero_ids: Sequence[int], config: ResponseConfig | None = None):
        self.hero_ids = tuple(int(h) for h in hero_ids)
        self.config = config or ResponseConfig()
        self._pos = {h: i for i, h in enumerate(self.hero_ids)}
        self.counts = np.zeros((2, N_BUCKETS, len(self.hero_ids)), dtype=np.float64)

    # -- fitting -----------------------------------------------------------
    @staticmethod
    def _phase(action_type: str) -> int:
        return 1 if str(action_type) == "pick" else 0

    @staticmethod
    def _bucket(step: int) -> int:
        return min(N_BUCKETS - 1, max(0, int(step) // BUCKET_SIZE))

    def fit(self, decisions: Iterable[dict | tuple[str, int, int]]) -> "OpponentResponseModel":
        """Accumulate ``(action_type, step, hero_id)`` observations.

        Dict records may use ``progress`` instead of ``step``.
        """
        for item in decisions:
            if isinstance(item, dict):
                action = str(item.get("action_type", item.get("action", "pick")))
                step = int(item.get("step", item.get("progress", 0)))
                hero = int(item["hero_id"])
            else:
                action, step, hero = str(item[0]), int(item[1]), int(item[2])
            i = self._pos.get(hero)
            if i is None:
                continue
            self.counts[self._phase(action), self._bucket(step), i] += 1.0
        return self

    # -- prediction --------------------------------------------------------
    def logits(self, obs: DraftObservation, temperature: float | None = None) -> np.ndarray:
        cfg = self.config
        phase = self._phase(obs.action_type)
        bucket = self._bucket(obs.action_index)
        hf = obs.hero_features
        meta = hf[:, 7] if phase == 1 else hf[:, 8]
        own_flag = hf[:, 1] if phase == 1 else hf[:, 2]
        roles = hf[:, 9:15]
        counts = own_flag @ roles  # (6,)
        need = np.clip(1.0 - counts, 0.0, 1.0)
        role_need = roles @ need
        log_prior = np.log(cfg.alpha + self.counts[phase, bucket])
        scores = (log_prior + cfg.meta_weight * np.asarray(meta, dtype=np.float64)
                  + cfg.role_weight * np.asarray(role_need, dtype=np.float64))
        scores = np.where(obs.mask, scores, -np.inf)
        return scores / max(1e-6, float(temperature or cfg.temperature))

    def predict(self, obs: DraftObservation, temperature: float | None = None) -> np.ndarray:
        """Legal-only, normalised next-move distribution ``p[H]``."""
        scores = self.logits(obs, temperature)
        if not np.isfinite(scores).any():
            raise ValueError("no legal action in observation")
        scores = np.where(np.isfinite(scores), scores, -np.inf)
        shifted = scores - np.max(scores)
        p = np.exp(shifted)
        total = p.sum()
        if total <= 0:
            raise ValueError("degenerate response distribution")
        p /= total
        p[~obs.mask] = 0.0
        return p

    def response_distribution(self, obs: DraftObservation) -> np.ndarray:
        """Alias matching the six-layer architecture vocabulary."""
        return self.predict(obs)

    def predict_next(self, obs: DraftObservation, top_k: int = 5) -> list[tuple[int, float]]:
        p = self.predict(obs)
        order = np.argsort(-p)[:max(0, top_k)]
        return [(self.hero_ids[int(i)], float(p[i])) for i in order if p[i] > 0]

    def topk(self, obs: DraftObservation, k: int = 5) -> list[tuple[int, float]]:
        return self.predict_next(obs, k)


class DistributionOpponent:
    """Adapt a response distribution to the ``Opponent.act`` protocol."""

    name = "response_model"

    def __init__(self, model: OpponentResponseModel, deterministic: bool = False):
        self.model = model
        self.deterministic = deterministic

    def distribution(self, obs: DraftObservation) -> np.ndarray:
        return self.model.predict(obs)

    def act(self, obs: DraftObservation, rng: np.random.Generator) -> int:
        p = self.distribution(obs)
        if self.deterministic:
            return int(np.argmax(p))
        return int(rng.choice(len(p), p=p))
