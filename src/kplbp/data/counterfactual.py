"""Context-aware draft value from Tianyuan Zhiyi pair win rates.

This module turns the scraped large-sample public-match statistics into a
queryable "draft value" model.  It is intentionally independent of the RL
policy so it can be used as:

* an auxiliary reward / value target during PPO fine-tuning;
* an analysis tool ("what would this swap have been worth?");
* a feature source for a future context-aware policy.

The label table itself is built by ``scripts/build_counterfactual.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from ..paths import PROCESSED_DIR

PAIR_STATS = PROCESSED_DIR / "tyzy_pair_stats.parquet"
LABELS = PROCESSED_DIR / "counterfactual_labels.parquet"


@dataclass
class CounterfactualValue:
    """Pair-win-rate lookup with a context-aware ``value`` query."""

    syn: dict[tuple[int, int], tuple[float, int]]
    cnt: dict[tuple[int, int], tuple[float, int]]
    syn_weight: float = 0.5
    cnt_weight: float = 0.5
    cap: int = 3000

    @classmethod
    def load(cls, path: Path = PAIR_STATS) -> "CounterfactualValue":
        df = pd.read_parquet(path)
        df = df[df["other_hero_id"].notna()].copy()
        df["other_hero_id"] = df["other_hero_id"].astype(int)
        # Keep the largest-sample observation for each pair.
        df = df.sort_values("n_matches", ascending=False)

        def make(relation: str) -> dict[tuple[int, int], tuple[float, int]]:
            sub = df[df["relation"] == relation]
            return {
                (int(r.hero_id), int(r.other_hero_id)): (float(r.win_rate), int(r.n_matches))
                for r in sub.drop_duplicates(["hero_id", "other_hero_id"]).itertuples()
            }

        return cls(syn=make("synergy"), cnt=make("matchup"))

    def component(
        self,
        hero_id: int,
        others: Sequence[int],
        table: dict[tuple[int, int], tuple[float, int]],
    ) -> tuple[float, int]:
        num = den = 0.0
        n_total = 0
        for other in others:
            item = table.get((int(hero_id), int(other)))
            if item is None:
                continue
            wr, n = item
            w = float(min(n, self.cap))
            num += wr * w
            den += w
            n_total += n
        return (num / den if den else 0.5), n_total

    def value(self, hero_id: int, own_picks: Sequence[int], enemy_picks: Sequence[int]) -> float:
        """Draft value in [0, 1] for ``hero_id`` given the other nine heroes."""
        own = [h for h in own_picks if int(h) != int(hero_id)]
        s, _ = self.component(hero_id, own, self.syn)
        c, _ = self.component(hero_id, enemy_picks, self.cnt)
        w = self.syn_weight + self.cnt_weight
        return float((self.syn_weight * s + self.cnt_weight * c) / max(w, 1e-8))

    def swap_delta(
        self,
        old_hero: int,
        new_hero: int,
        own_picks: Sequence[int],
        enemy_picks: Sequence[int],
    ) -> float:
        """Positive means ``new_hero`` is stronger in this exact context."""
        return self.value(new_hero, own_picks, enemy_picks) - self.value(
            old_hero, own_picks, enemy_picks
        )


def load_labels(path: Path = LABELS) -> pd.DataFrame:
    return pd.read_parquet(path)


def auxiliary_reward(
    model: CounterfactualValue,
    blue_picks: Sequence[int],
    red_picks: Sequence[int],
    scale: float = 1.0,
) -> float:
    """Margin-like auxiliary reward: mean blue value minus mean red value.

    Centered around 0 so it can be added to the existing phase / value /
    series rewards without changing their scale assumptions.
    """
    b = float(np.mean([model.value(h, blue_picks, red_picks) for h in blue_picks]))
    r = float(np.mean([model.value(h, red_picks, blue_picks) for h in red_picks]))
    return scale * (b - r)
