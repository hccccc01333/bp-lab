"""Draft-value model used as the Stage-1 reward.

Why this exists
---------------
A KPL-only win-probability simulator has almost no lineup signal beyond team
Elo (see ``reports/experiment_results.md``).  Optimising PPO directly against
that reward learns noise.  This value model provides a reproducible,
inspectable proxy for "is this a good draft?":

* **hero priority**: historical pick rate + ban rate in the current era;
* **role coverage**: one hero for each of the five lanes, with a penalty for
  duplicates / missing lanes.

It is deliberately *not* a win-probability claim.  Stage 1 uses it to learn
drafting and series resource allocation; the calibrated win simulator remains
a secondary reward and the independent judge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .draft import HeroTable, N_ROLES, ROLE_INDEX


@dataclass
class HeroValueModel:
    hero_ids: tuple[int, ...]
    hero_value: np.ndarray  # (H,) in [0, 1]
    role_onehot: np.ndarray  # (H, N_ROLES)
    hero_weight: float = 0.6
    role_weight: float = 0.4
    duplicate_penalty: float = 0.0

    def __post_init__(self) -> None:
        self._pos = {h: i for i, h in enumerate(self.hero_ids)}
        self._lane_slots = N_ROLES - 1  # last role is "unknown"

    @classmethod
    def from_records(
        cls,
        records,
        hero_ids: Sequence[int],
        pick_col: str = "pick_rate_2025_26",
        ban_col: str = "ban_rate",
        hero_weight: float = 0.6,
        role_weight: float = 0.4,
        dapan: dict[int, dict] | None = None,
        dapan_segment: str = "match",
        dapan_weight: float = 0.3,
    ) -> "HeroValueModel":
        from ..data.dapan import get_metric

        by_id = {int(r["hero_id"]): r for r in records}
        ids = tuple(int(h) for h in hero_ids)
        pick = np.zeros(len(ids), dtype=float)
        ban = np.zeros(len(ids), dtype=float)
        roles = np.zeros((len(ids), N_ROLES), dtype=np.float32)
        for i, hid in enumerate(ids):
            row = by_id.get(hid)
            if row is None:
                roles[i, ROLE_INDEX["unknown"]] = 1.0
                continue
            pick[i] = float(row.get(pick_col, 0.0) or 0.0)
            ban[i] = float(row.get(ban_col, 0.0) or 0.0)
            role = str(row.get("role", "unknown"))
            roles[i, ROLE_INDEX.get(role, ROLE_INDEX["unknown"])] = 1.0
        value = 0.5 * _rank01(pick) + 0.5 * _rank01(ban)
        if dapan is not None:
            d_win = np.full(len(ids), np.nan, dtype=float)
            d_pick = np.full(len(ids), np.nan, dtype=float)
            d_ban = np.full(len(ids), np.nan, dtype=float)
            for i, hid in enumerate(ids):
                for arr, metric in ((d_win, "win_rate"), (d_pick, "pick_rate"), (d_ban, "ban_rate")):
                    v = get_metric(dapan, hid, dapan_segment, metric)
                    if v is not None:
                        arr[i] = v
            covered = ~np.isnan(d_pick) | ~np.isnan(d_ban)
            if covered.any():
                dval = (
                    0.4 * _rank01(np.nan_to_num(d_win, nan=0.0))
                    + 0.3 * _rank01(np.nan_to_num(d_pick, nan=0.0))
                    + 0.3 * _rank01(np.nan_to_num(d_ban, nan=0.0))
                )
                value = np.where(
                    covered,
                    (1.0 - dapan_weight) * value + dapan_weight * dval,
                    value,
                )
        return cls(
            hero_ids=ids,
            hero_value=value.astype(np.float32),
            role_onehot=roles,
            hero_weight=hero_weight,
            role_weight=role_weight,
        )

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        hero_ids: Sequence[int],
        pick_col: str = "pick_rate_2025_26",
        ban_col: str = "ban_rate",
        hero_weight: float = 0.6,
        role_weight: float = 0.4,
    ) -> "HeroValueModel":
        by_id = {int(r.hero_id): r for r in frame.itertuples(index=False)}
        ids = tuple(int(h) for h in hero_ids)
        pick = np.zeros(len(ids), dtype=float)
        ban = np.zeros(len(ids), dtype=float)
        roles = np.zeros((len(ids), N_ROLES), dtype=np.float32)
        for i, hid in enumerate(ids):
            row = by_id.get(hid)
            if row is None:
                roles[i, ROLE_INDEX["unknown"]] = 1.0
                continue
            pick[i] = float(getattr(row, pick_col, 0.0) or 0.0)
            ban[i] = float(getattr(row, ban_col, 0.0) or 0.0)
            role = str(getattr(row, "role", "unknown"))
            roles[i, ROLE_INDEX.get(role, ROLE_INDEX["unknown"])] = 1.0
        pick_rank = _rank01(pick)
        ban_rank = _rank01(ban)
        value = 0.5 * pick_rank + 0.5 * ban_rank
        return cls(
            hero_ids=ids,
            hero_value=value.astype(np.float32),
            role_onehot=roles,
            hero_weight=hero_weight,
            role_weight=role_weight,
        )

    # -- scoring ----------------------------------------------------------
    def role_coverage(self, picks: Sequence[int]) -> float:
        idx = [self._pos[h] for h in picks if h in self._pos]
        if not idx:
            return 0.0
        counts = self.role_onehot[idx].sum(axis=0)[: self._lane_slots]
        # One point per covered lane, scaled to [0,1].
        return float(np.clip(counts > 0, 0, 1).sum() / self._lane_slots)

    def comp_value(self, picks: Sequence[int]) -> float:
        idx = [self._pos[h] for h in picks if h in self._pos]
        if not idx:
            return 0.0
        hero = float(self.hero_value[idx].mean())
        coverage = self.role_coverage(picks)
        return self.hero_weight * hero + self.role_weight * coverage

    def value_margin(self, blue_picks: Sequence[int], red_picks: Sequence[int]) -> float:
        return self.comp_value(blue_picks) - self.comp_value(red_picks)

    def to_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "hero_id": self.hero_ids,
                "hero_value": self.hero_value,
                "role": [
                    ["对抗路", "打野", "中路", "发育路", "游走", "unknown"][int(np.argmax(r))]
                    for r in self.role_onehot
                ],
            }
        )


def _rank01(x: np.ndarray) -> np.ndarray:
    """Rank-normalise to [0, 1]; tied values share their average rank.

    A plain double ``argsort`` gives ties distinct ordinal ranks, so two
    heroes with identical historical rates would receive different values
    and therefore different rewards.  Averaging inside each run of equal
    values keeps the mapping deterministic and tie-preserving.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return x
    if n == 1:
        return np.ones(1)
    order = np.argsort(x, kind="stable")
    xs = x[order]
    cuts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1], True])
    counts = np.diff(cuts)
    run_avg = np.add.reduceat(np.arange(n, dtype=float), cuts[:-1]) / counts
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.repeat(run_avg, counts)
    return ranks / (n - 1)


def value_model_for_table(
    hero_table: HeroTable,
    frame: pd.DataFrame,
    pick_col: str = "pick_rate_2025_26",
) -> HeroValueModel:
    return HeroValueModel.from_frame(frame, hero_table.hero_ids, pick_col=pick_col)
