"""As-of hero meta rates built only from games available at decision time.

V1 limitation being fixed here
------------------------------
``heroes.parquet`` pick/ban rates are computed over the whole corpus, so every
V1 method saw future information.  This module reconstructs the same signal
from the game archive with a strict ``>= 2`` day lag: for a decision dated
``d``, only games dated at most ``d - 2`` may contribute.  Snapshot convention
follows ``kplbp.bench.tasks.meta_prior_vector`` (a snapshot dated ``x``
contains games played on ``x``).

The resulting rates are on the same [0, 1] scale as ``HeroTable`` (normalised
by the leading hero), so methods need no code changes: the benchmark simply
swaps ``task.state.hero_table`` for one carrying the lagged arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from kplbp.bench.tasks import lagged_snapshot_date
from kplbp.env.draft import HeroTable
from kplbp.paths import PROCESSED_DIR

META_LAG_DAYS = 2
#: Full public match archive, WITHOUT any retrospective rework filter.
#: V4 builds as-of meta rates from this corpus: a rate at date d must reflect
#: what was observable at d, not which games a 2026 audit later kept.
OBSERVABLE_GAMES = PROCESSED_DIR / "games.parquet"


def _hero_ids(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, str):
        import ast

        try:
            return [int(x) for x in ast.literal_eval(value)]
        except (ValueError, SyntaxError):
            return []
    try:
        return [int(x) for x in value]
    except (TypeError, ValueError):
        return []


@dataclass
class LaggedMetaRates:
    """Cumulative daily pick/ban counts with a per-date lookup."""

    hero_ids: tuple[int, ...]
    dates: tuple[str, ...]
    pick_counts: np.ndarray  # (n_dates + 1, n_heroes)
    ban_counts: np.ndarray
    lag_days: int = META_LAG_DAYS
    _tables: dict[str, tuple[HeroTable, str]] = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def from_games(
        cls,
        games: pd.DataFrame,
        hero_ids: Sequence[int],
        *,
        lag_days: int = META_LAG_DAYS,
    ) -> "LaggedMetaRates":
        """Build cumulative count cubes from a (validity-gated) games frame."""
        if lag_days < META_LAG_DAYS:
            raise ValueError(f"lag_days must be >= {META_LAG_DAYS}")
        ids = tuple(int(h) for h in hero_ids)
        pos = {h: i for i, h in enumerate(ids)}
        day_strings = pd.to_datetime(games["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        frame = games.assign(day_key=day_strings).dropna(subset=["day_key"])
        dates = tuple(sorted(frame["day_key"].unique().tolist()))
        day_pos = {d: i + 1 for i, d in enumerate(dates)}
        picks = np.zeros((len(dates) + 1, len(ids)), dtype=np.float64)
        bans = np.zeros_like(picks)
        for row in frame.itertuples(index=False):
            di = day_pos.get(str(row.day_key)[:10])
            if di is None:
                continue
            for col, cube in (("picks_blue", picks), ("picks_red", picks),
                              ("bans_blue", bans), ("bans_red", bans)):
                for hid in _hero_ids(getattr(row, col, None)):
                    j = pos.get(int(hid))
                    if j is not None:
                        cube[di, j] += 1.0
        return cls(
            hero_ids=ids,
            dates=dates,
            pick_counts=np.cumsum(picks, axis=0),
            ban_counts=np.cumsum(bans, axis=0),
            lag_days=lag_days,
        )

    @classmethod
    def from_observable_games(
        cls,
        hero_ids: Sequence[int],
        *,
        games_path: str | Path | None = None,
        lag_days: int = META_LAG_DAYS,
    ) -> "LaggedMetaRates":
        """Build rates from the full observable archive (V4, no rework filter).

        ``games_path=None`` resolves to :data:`OBSERVABLE_GAMES`.  Passing an
        evaluation corpus (e.g. ``games_with_nov.parquet``) keeps the forward
        window observable as well; both are public match archives, not
        retrospectively filtered research corpora.
        """
        path = Path(games_path) if games_path is not None else OBSERVABLE_GAMES
        return cls.from_games(pd.read_parquet(path), hero_ids, lag_days=lag_days)

    def snapshot_date(self, as_of_date: str) -> str:
        return lagged_snapshot_date(as_of_date, self.lag_days)

    def rates_for(self, as_of_date: str) -> tuple[np.ndarray, np.ndarray, str]:
        """Return ``(pick_rate, ban_rate, snapshot_date)`` for one decision date."""
        cutoff = self.snapshot_date(as_of_date)
        idx = int(np.searchsorted(np.asarray(self.dates), cutoff, side="right")) - 1
        if idx < 0:
            zeros = np.zeros(len(self.hero_ids), dtype=np.float32)
            return zeros, zeros.copy(), (self.dates[0] if self.dates else cutoff)
        pick = self.pick_counts[idx + 1]
        ban = self.ban_counts[idx + 1]
        # Same normalisation convention as HeroTable.from_frame: divide by the
        # leading hero so rates stay in [0, 1] and keep their priority meaning.
        pick_max, ban_max = float(pick.max()), float(ban.max())
        pick_rate = (pick / pick_max) if pick_max > 0 else np.zeros_like(pick)
        ban_rate = (ban / ban_max) if ban_max > 0 else np.zeros_like(ban)
        return pick_rate.astype(np.float32), ban_rate.astype(np.float32), self.dates[idx]

    def table_for(self, as_of_date: str, base_table: HeroTable) -> tuple[HeroTable, str]:
        """Cached date-specific HeroTable sharing ids / names / roles with ``base``."""
        key = str(as_of_date)[:10]
        if key in self._tables:
            return self._tables[key]
        pick, ban, snapshot = self.rates_for(key)
        table = replace(base_table, meta_pick_rate=pick, meta_ban_rate=ban)
        self._tables[key] = (table, snapshot)
        return table, snapshot
