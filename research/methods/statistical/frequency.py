"""A01: conditional frequency baseline with a first-order Markov term.

A transparent, non-parametric coach-action predictor.  It estimates
``P(hero | phase, side, game bucket, own role coverage)`` with Laplace
smoothing toward a global prior derived from the hero table's meta rates, and
blends in a first-order transition term from the coach's immediately
preceding same-side pick (or ban).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from research.core.interfaces import Prediction
from research.methods.base import (
    NpzPolicyMixin,
    label_index_of,
    legal_mask_of,
    masked_probs,
    make_prediction,
)


class FrequencyPolicy(NpzPolicyMixin):
    """Smoothed conditional-frequency + Markov coach-action predictor.

    Status: research surrogate -- a transparent statistical baseline, not a
    reproduction of a deployed coach model.  Data-validity policy (which
    corpus is trusted) is controlled by the benchmark, not by this method.

    Parameters
    ----------
    alpha:
        Laplace smoothing strength toward the global meta prior.  Larger
        values shrink sparse conditional cells harder toward the prior.
    markov_weight:
        Mixing weight of the first-order own-previous-action transition
        table against the conditional frequency table, in ``[0, 1]``.
    n_game_buckets:
        Number of game-index buckets (game 1..N map to bucket 0..N-1, with
        game indices beyond N folded into the last bucket).
    seed:
        RNG seed.  Kept for interface uniformity; the estimator itself is
        deterministic given the training tasks.
    """

    name = "A01_frequency"
    family = "statistical"

    def __init__(
        self,
        alpha: float = 1.0,
        markov_weight: float = 0.25,
        n_game_buckets: int = 5,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        self.alpha = float(alpha)
        self.markov_weight = float(np.clip(markov_weight, 0.0, 1.0))
        self.n_game_buckets = max(1, int(n_game_buckets))
        self.seed = int(seed)

        self.hero_ids: tuple[int, ...] = ()
        self.prior: np.ndarray = np.zeros(0, dtype=np.float64)
        self.counts: np.ndarray = np.zeros((2, 2, 0, 6, 0), dtype=np.float64)
        self.trans: np.ndarray = np.zeros((2, 0, 0), dtype=np.float64)
        self._fitted = False

    # -- context helpers ----------------------------------------------------
    def _bucket(self, task: Any) -> int:
        try:
            game_index = int(getattr(task, "game_index", 1))
        except (TypeError, ValueError):
            game_index = 1
        return min(max(game_index, 1), self.n_game_buckets) - 1

    def _role_fill(self, task: Any) -> int:
        """Number of distinct roles already covered by own-side picks (0..5)."""
        table = task.state.hero_table
        role_onehot = np.asarray(table.role_onehot, dtype=np.float64)
        if role_onehot.ndim != 2:
            return 0
        hero_role = np.argmax(role_onehot, axis=1)
        pos = {int(h): i for i, h in enumerate(table.hero_ids)}
        side = str(getattr(task, "side", "blue"))
        picks = list(task.state.picks(side)) if hasattr(task.state, "picks") else []
        roles = {int(hero_role[pos[int(h)]]) for h in picks if int(h) in pos}
        # Ignore the "unknown" bucket (last role) when counting coverage.
        roles = {r for r in roles if r < 5}
        return min(len(roles), 5)

    def _context(self, task: Any) -> tuple[int, int, int, int]:
        phase = 0 if str(getattr(task, "phase", "ban")) == "ban" else 1
        side = 0 if str(getattr(task, "side", "blue")) == "blue" else 1
        return phase, side, self._bucket(task), self._role_fill(task)

    def _previous_own_hero(self, task: Any) -> int | None:
        """Index of the most recent earlier same-side pick (or ban)."""
        state = task.state
        pos = {int(h): i for i, h in enumerate(state.hero_table.hero_ids)}
        side = str(getattr(task, "side", "blue"))
        phase = str(getattr(task, "phase", "ban"))
        if phase == "pick" and hasattr(state, "picks"):
            picks = list(state.picks(side))
            return int(pos[int(picks[-1])]) if picks and int(picks[-1]) in pos else None
        if phase == "ban" and hasattr(state, "bans"):
            bans = list(state.bans(side))
            return int(pos[int(bans[-1])]) if bans and int(bans[-1]) in pos else None
        return None

    # -- interface ----------------------------------------------------------
    def fit(
        self,
        train_tasks: Sequence[Any],
        val_tasks: Sequence[Any] | None = None,
    ) -> "FrequencyPolicy":
        """Estimate the conditional and transition tables from train tasks.

        ``val_tasks`` is accepted for interface compatibility but its labels
        are never used for fitting (no validation-label leakage).
        """
        del val_tasks
        tasks = list(train_tasks)
        if not tasks:
            raise ValueError("FrequencyPolicy.fit needs at least one train task")
        self.hero_ids = tuple(int(h) for h in tasks[0].state.hero_table.hero_ids)
        n_heroes = len(self.hero_ids)

        table = tasks[0].state.hero_table
        pick = np.asarray(table.meta_pick_rate, dtype=np.float64)
        ban = np.asarray(table.meta_ban_rate, dtype=np.float64)
        raw = 0.5 * (pick + ban) + 1e-6
        self.prior = raw / raw.sum()

        self.counts = np.zeros((2, 2, self.n_game_buckets, 6, n_heroes), dtype=np.float64)
        self.trans = np.zeros((2, n_heroes, n_heroes), dtype=np.float64)
        for task in tasks:
            phase, side, bucket, role_fill = self._context(task)
            label = label_index_of(task)
            if 0 <= label < n_heroes:
                self.counts[phase, side, bucket, role_fill, label] += 1.0
            prev = self._previous_own_hero(task)
            if prev is not None and 0 <= label < n_heroes:
                self.trans[phase, prev, label] += 1.0
        self._fitted = True
        return self

    def predict(self, task: Any) -> Prediction:
        """Return the full legal-pool distribution for one decision."""
        if not self._fitted:
            raise RuntimeError("FrequencyPolicy.predict called before fit")
        import time

        t0 = time.perf_counter()
        phase, side, bucket, role_fill = self._context(task)
        cell = self.counts[phase, side, bucket, role_fill]
        p_freq = (cell + self.alpha * self.prior) / (cell.sum() + self.alpha)

        probs = p_freq
        prev = self._previous_own_hero(task)
        if prev is not None and self.markov_weight > 0.0:
            trans_row = self.trans[phase, prev]
            if trans_row.sum() > 0.0:
                p_markov = (trans_row + self.alpha * self.prior) / (
                    trans_row.sum() + self.alpha
                )
                probs = (1.0 - self.markov_weight) * p_freq + self.markov_weight * p_markov

        scores = np.log(np.clip(probs, 1e-12, None))
        legal_probs = masked_probs(scores, legal_mask_of(task))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return make_prediction(task, legal_probs, latency_ms)

    # -- persistence --------------------------------------------------------
    def _state_dict(self) -> dict[str, np.ndarray]:
        return {
            "alpha": np.array(self.alpha),
            "markov_weight": np.array(self.markov_weight),
            "n_game_buckets": np.array(self.n_game_buckets),
            "seed": np.array(self.seed),
            "hero_ids": np.asarray(self.hero_ids, dtype=np.int64),
            "prior": self.prior,
            "counts": self.counts,
            "trans": self.trans,
        }

    def _restore_state(self, state: dict[str, np.ndarray]) -> None:
        self.alpha = float(state["alpha"])
        self.markov_weight = float(state["markov_weight"])
        self.n_game_buckets = int(state["n_game_buckets"])
        self.seed = int(state["seed"])
        self.hero_ids = tuple(int(h) for h in state["hero_ids"])
        self.prior = np.asarray(state["prior"], dtype=np.float64)
        self.counts = np.asarray(state["counts"], dtype=np.float64)
        self.trans = np.asarray(state["trans"], dtype=np.float64)
        self._fitted = True
