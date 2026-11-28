"""Strict hero-rework filtering for historical BP training data.

A game is kept only when none of its ten picks or seven bans had a major
mechanism change *after* the game date.  See ``scripts/analyze_hero_reworks.py``
for the classifier and the generated audit tables.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

REWORK_DIR = Path("data/processed/hero_reworks")
TIERS = ("tier_b", "tier_a")
# Global version family switch V10x -> V11x, derived from the ``version``
# field of the tianyuan adjustment history (V101 first seen 2024-09-25,
# V111 first seen 2025-09-25).  Games before this date predate the current
# global version family (equipment / map / season-wide changes).
GLOBAL_VERSION_CUTOFF = pd.Timestamp("2025-09-25")


def apply_global_cutoff(games: pd.DataFrame, cutoff: pd.Timestamp = GLOBAL_VERSION_CUTOFF) -> pd.DataFrame:
    """Keep only games at or after the global version family switch."""
    return games[pd.to_datetime(games["date"]) >= cutoff].copy()


def load_valid_from(tier: str = "tier_b", rework_dir: Path = REWORK_DIR) -> dict[int, pd.Timestamp]:
    """Map hero id -> date of its last major change."""
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier}; expected one of {TIERS}")
    table = pd.read_csv(rework_dir / f"hero_valid_from_{tier}.csv")
    return {
        int(h): pd.Timestamp(d)
        for h, d in zip(table.hero_id, table.last_major_date)
    }


def _hero_ids(value: object) -> list[int]:
    if isinstance(value, str) and value.startswith("["):
        try:
            return [int(x) for x in ast.literal_eval(value)]
        except (ValueError, SyntaxError):
            return []
    if value is None or isinstance(value, (str, bytes)):
        return []
    try:
        return [int(x) for x in value]
    except (TypeError, ValueError):
        return []


def stale_heroes(row: pd.Series, valid_from: dict[int, pd.Timestamp]) -> list[int]:
    """Hero ids whose mechanism changed after this game was played."""
    ids: set[int] = set()
    for col in ("picks_blue", "picks_red", "bans_blue", "bans_red"):
        ids.update(_hero_ids(getattr(row, col, None)))
    game_date = pd.Timestamp(row.date)
    return sorted(hid for hid in ids if hid in valid_from and valid_from[hid] > game_date)


def filter_games(
    games: pd.DataFrame, tier: str = "tier_b", rework_dir: Path = REWORK_DIR
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(valid_games, dropped_games)`` for the requested strictness tier.

    ``dropped_games`` keeps the original columns plus ``stale_hero_ids`` and
    ``n_stale`` for auditing.  ``valid_games`` has the original schema.
    """
    valid_from = load_valid_from(tier, rework_dir)
    stale = [stale_heroes(row, valid_from) for row in games.itertuples(index=False)]
    marked = games.copy()
    marked["stale_hero_ids"] = [[int(h) for h in s] for s in stale]
    marked["n_stale"] = [len(s) for s in stale]
    dropped = marked[marked.n_stale > 0]
    valid = marked[marked.n_stale == 0].drop(columns=["stale_hero_ids", "n_stale"])
    return valid, dropped
