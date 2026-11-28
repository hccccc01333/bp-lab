"""2-hero combo value model for terminal auxiliary reward.

Built from ``data/processed/tyzy_combo_winrates.parquet`` (real current-version
``/api/match/find`` combo win rates).  Only used at terminal 10-hero states;
never as step-level supervision.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd

from ..paths import PROCESSED_DIR

COMBOS = PROCESSED_DIR / "tyzy_combo_winrates.parquet"


class ComboValueModel:
    def __init__(
        self,
        lut: dict[frozenset[int], tuple[float, int]],
        pos_of: dict[int, int],
        cap: int = 3000,
    ) -> None:
        self.lut = lut
        self.pos_of = pos_of
        self.cap = int(cap)

    @classmethod
    def load(cls, path: Path = COMBOS, cap: int = 3000) -> "ComboValueModel":
        df = pd.read_parquet(path)
        lut: dict[frozenset[int], tuple[float, int]] = {}
        pos: dict[int, int] = {}
        for r in df.itertuples(index=False):
            a, b = int(r.hero_a), int(r.hero_b)
            lut[frozenset((a, b))] = (float(r.win_rate), int(r.n_matches))
            pos[a] = int(r.pos_a)
            pos[b] = int(r.pos_b)
        return cls(lut, pos, cap=cap)

    def value(self, hero: int, teammates: Sequence[int]) -> tuple[float, int]:
        """Sample-weighted mean combo win rate of ``hero`` with its teammates."""
        num = den = 0.0
        n = 0
        for mate in teammates:
            item = self.lut.get(frozenset((int(hero), int(mate))))
            if item is None:
                continue
            wr, cnt = item
            w = float(min(cnt, self.cap))
            num += wr * w
            den += w
            n += 1
        return (num / den if den else 0.5), n

    def team_value(self, picks: Sequence[int]) -> float:
        picks = [int(h) for h in picks]
        if not picks:
            return 0.5
        vals = [self.value(h, [m for m in picks if m != h])[0] for h in picks]
        return float(sum(vals) / len(vals))

    def value_margin(self, blue_picks: Sequence[int], red_picks: Sequence[int]) -> float:
        """Blue team mean combo value minus red team mean combo value."""
        return float(self.team_value(blue_picks) - self.team_value(red_picks))
