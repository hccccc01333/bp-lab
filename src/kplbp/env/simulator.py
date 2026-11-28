"""Thin wrappers around the lineup outcome model."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from ..models.outcome import CalibratedModel, FeatureSpec, OutcomeEnsemble, build_one


class WinSimulator(Protocol):
    def predict(
        self,
        blue_picks: list[int],
        red_picks: list[int],
        elo_diff: float = 0.0,
        game_index: int = 1,
        score_diff: int = 0,
    ) -> tuple[float, float]:
        """Return ``(P(blue wins), model uncertainty)``."""

    def sample_blue_win(
        self,
        blue_picks: list[int],
        red_picks: list[int],
        rng: np.random.Generator,
        elo_diff: float = 0.0,
        game_index: int = 1,
        score_diff: int = 0,
    ) -> bool:
        ...


class OutcomeSimulator:
    """Ensemble win-probability simulator.

    ``beta`` is a pessimistic offset used for action evaluation, not for
    sampling the game outcome.  Training can additionally subtract
    ``beta * std`` from the reward to discourage high-uncertainty comps.
    """

    def __init__(self, ensemble: OutcomeEnsemble, year: int = 2026, beta: float = 0.0):
        self.ensemble = ensemble
        self.year = int(year)
        self.beta = float(beta)

    @classmethod
    def load(cls, path: Path, year: int = 2026, beta: float = 0.0) -> "OutcomeSimulator":
        return cls(OutcomeEnsemble.load(path), year=year, beta=beta)

    def predict(
        self,
        blue_picks: list[int],
        red_picks: list[int],
        elo_diff: float = 0.0,
        game_index: int = 1,
        score_diff: int = 0,
        comfort: np.ndarray | None = None,
    ) -> tuple[float, float]:
        p, std = self.ensemble.predict_one(
            picks_blue=blue_picks,
            picks_red=red_picks,
            elo_diff=elo_diff,
            game_index=game_index,
            score_diff=score_diff,
            year=self.year,
            comfort=comfort,
        )
        return float(p), float(std)

    def predict_pessimistic(
        self,
        blue_picks: list[int],
        red_picks: list[int],
        elo_diff: float = 0.0,
        game_index: int = 1,
        score_diff: int = 0,
    ) -> float:
        p, std = self.predict(blue_picks, red_picks, elo_diff, game_index, score_diff)
        return float(np.clip(p - self.beta * std, 1e-4, 1 - 1e-4))

    def sample_blue_win(
        self,
        blue_picks: list[int],
        red_picks: list[int],
        rng: np.random.Generator,
        elo_diff: float = 0.0,
        game_index: int = 1,
        score_diff: int = 0,
    ) -> bool:
        p, _ = self.predict(blue_picks, red_picks, elo_diff, game_index, score_diff)
        return bool(rng.random() < p)


class ConstantSimulator:
    """Deterministic test double; blue has a fixed edge."""

    def __init__(self, blue_edge: float = 0.05):
        self.blue_edge = float(blue_edge)

    def predict(self, blue_picks, red_picks, elo_diff=0.0, game_index=1, score_diff=0):
        p = float(np.clip(0.5 + self.blue_edge + 0.0001 * elo_diff, 0.001, 0.999))
        return p, 0.0

    def sample_blue_win(self, blue_picks, red_picks, rng, elo_diff=0.0, game_index=1, score_diff=0):
        p, _ = self.predict(blue_picks, red_picks, elo_diff, game_index, score_diff)
        return bool(rng.random() < p)


class LinearSimulator:
    """Single calibrated linear model, for memory-constrained RL training.

    The win-probability channel is secondary to the draft-value reward; using
    the linear member instead of the full bootstrap ensemble cuts process RSS
    by ~120 MB and removes LightGBM from the inner loop.
    """

    def __init__(
        self,
        model: CalibratedModel,
        spec: FeatureSpec,
        year: int = 2026,
        std: float = 0.03,
        beta: float = 0.0,
    ):
        self.model = model
        self.spec = spec
        self.year = int(year)
        self.std = float(std)
        self.beta = float(beta)

    def predict(
        self,
        blue_picks: list[int],
        red_picks: list[int],
        elo_diff: float = 0.0,
        game_index: int = 1,
        score_diff: int = 0,
    ) -> tuple[float, float]:
        X = build_one(
            self.spec,
            blue_picks,
            red_picks,
            elo_diff=elo_diff,
            game_index=game_index,
            score_diff=score_diff,
            year=self.year,
        )
        p = float(self.model.predict_proba(X)[0])
        return float(np.clip(p, 1e-4, 1 - 1e-4)), self.std

    def predict_pessimistic(
        self,
        blue_picks: list[int],
        red_picks: list[int],
        elo_diff: float = 0.0,
        game_index: int = 1,
        score_diff: int = 0,
    ) -> float:
        p, std = self.predict(blue_picks, red_picks, elo_diff, game_index, score_diff)
        return float(np.clip(p - self.beta * std, 1e-4, 1 - 1e-4))

    def sample_blue_win(
        self,
        blue_picks: list[int],
        red_picks: list[int],
        rng: np.random.Generator,
        elo_diff: float = 0.0,
        game_index: int = 1,
        score_diff: int = 0,
    ) -> bool:
        p, _ = self.predict(blue_picks, red_picks, elo_diff, game_index, score_diff)
        return bool(rng.random() < p)
