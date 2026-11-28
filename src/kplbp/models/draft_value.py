"""Inference interface for the v2 draft-value model.

The model answers ``P(team1 wins | both lineups, Elo, year, series state,
as-of player features)``.  It is a bootstrap ensemble of L2 logistic models,
Platt-calibrated on a validation window.

Feature layout (must match ``scripts/fit_draft_value_v2.py``):

    [ hero one-hot team1 (H) | hero one-hot team2 (H) | year one-hot (Y) |
      elo/400 | game_no | score_diff | prev_win | player z-scores (45) ]

Usage
-----
    from kplbp.models.draft_value import DraftValueModel

    m = DraftValueModel.from_npz("runs/draft_value_v2_boot.npz")
    p, sigma = m.score_draft(picks1=[...], picks2=[...], elo=120.0, year=2026,
                             series={"game_no": 2, "score": 1, "prev": 1.0},
                             player_features=None)
    # player_features=None degrades to base-only (AUC ~0.605); pass the 45-dim
    # as-of vector when available (AUC ~0.632).

Notes
-----
* ``sigma`` is bootstrap parameter uncertainty and is small (~0.03); it is a
  confidence *rank*, not a calibrated predictive interval.  A novelty-based
  sigma (distance to training drafts) is the next step for counterfactual use.
* Hero ids not in the model vocabulary are ignored (zero row), so callers
  should pass canonical ids from the model's ``hero_ids``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class DraftValueModel:
    coef: np.ndarray          # (B, d)
    intercept: np.ndarray     # (B,)
    platt: tuple[float, float]
    mu: np.ndarray            # (45,)
    sd: np.ndarray            # (45,)
    hero_ids: np.ndarray      # (H,)
    years: np.ndarray         # (Y,)

    @classmethod
    def from_npz(cls, path: str | Path) -> "DraftValueModel":
        z = np.load(path)
        return cls(
            coef=np.asarray(z["coef"], dtype=np.float64),
            intercept=np.asarray(z["intercept"], dtype=np.float64),
            platt=(float(z["platt"][0]), float(z["platt"][1])),
            mu=np.asarray(z["mu"], dtype=np.float64),
            sd=np.asarray(z["sd"], dtype=np.float64),
            hero_ids=np.asarray(z["hero_ids"], dtype=np.int64),
            years=np.asarray(z["years"], dtype=np.int64),
        )

    @property
    def n_player(self) -> int:
        return int(self.mu.shape[0])

    def _vector(self, picks1, picks2, elo, year, series=None, player_features=None) -> np.ndarray:
        H = len(self.hero_ids)
        pos = {int(h): i for i, h in enumerate(self.hero_ids.tolist())}
        x = np.zeros(2 * H + len(self.years) + 1 + 3 + self.n_player, dtype=np.float64)
        for h in picks1:
            j = pos.get(int(h))
            if j is not None:
                x[j] = 1.0
        for h in picks2:
            j = pos.get(int(h))
            if j is not None:
                x[H + j] = 1.0
        if int(year) in self.years.tolist():
            x[2 * H + self.years.tolist().index(int(year))] = 1.0
        x[2 * H + len(self.years)] = float(elo) / 400.0
        s = series or {}
        x[2 * H + len(self.years) + 1] = float(s.get("game_no", 0.0))
        x[2 * H + len(self.years) + 2] = float(s.get("score", 0.0))
        x[2 * H + len(self.years) + 3] = float(s.get("prev", 0.5))
        base = 2 * H + len(self.years) + 4
        if player_features is not None:
            pf = np.asarray(player_features, dtype=np.float64)
            if pf.shape[0] != self.n_player:
                raise ValueError(f"player_features must have {self.n_player} dims, got {pf.shape[0]}")
            x[base:] = (pf - self.mu) / self.sd
        return x

    def score_draft(self, picks1, picks2, elo, year, series=None, player_features=None):
        """Return (p_calibrated, sigma) for team1 (picks1) vs team2 (picks2)."""
        x = self._vector(picks1, picks2, elo, year, series, player_features)
        logits = self.coef @ x + self.intercept
        p_b = 1.0 / (1.0 + np.exp(-logits))
        p = float(p_b.mean())
        sigma = float(p_b.std())
        a, b = self.platt
        p_cal = 1.0 / (1.0 + np.exp(-(a * p + b)))
        return float(p_cal), sigma


__all__ = ["DraftValueModel"]
