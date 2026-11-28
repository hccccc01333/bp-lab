"""Map KPL games (games.parquet) to head coach via an external KPL win-rate dataset.

Coach tenure source: external dataset data/meta/coach_tenures.csv (path via $KPL_SOURCE_ROOT)
(Liquipedia season rosters + official mid-season change announcements,
confidence=medium).  Join on team name and date in [valid_from, valid_to].

This is a SHARED helper used by the coach MoE feasibility analysis.
"""
from __future__ import annotations
import os

from pathlib import Path

import numpy as np
import pandas as pd

TENURE = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/meta/coach_tenures.csv"
GAMES = Path(__file__).resolve().parents[1] / "data/processed/games.parquet"


def load_coach_map() -> pd.DataFrame:
    c = pd.read_csv(TENURE)
    c["valid_from"] = pd.to_datetime(c["valid_from"])
    c["valid_to"] = pd.to_datetime(c["valid_to"])
    return c


def attach_coach(games: pd.DataFrame, coach: pd.DataFrame) -> pd.DataFrame:
    """Add coach_blue / coach_red columns by (team_name, game date)."""
    g = games.copy()
    g["gdate"] = pd.to_datetime(g["date"])
    by_team = {t: sub for t, sub in coach.groupby("team")}

    def lookup(team, day):
        sub = by_team.get(str(team))
        if sub is None:
            return None
        m = sub[(sub["valid_from"] <= day) & (day <= sub["valid_to"])]
        if m.empty:
            return None
        # prefer the latest-starting tenure (mid-season changes)
        return m.sort_values("valid_from").iloc[-1]["coach_id"]

    g["coach_blue"] = [lookup(t, d) for t, d in zip(g["blue_team"], g["gdate"])]
    g["coach_red"] = [lookup(t, d) for t, d in zip(g["red_team"], g["gdate"])]
    return g


if __name__ == "__main__":
    c = load_coach_map()
    g = pd.read_parquet(GAMES)
    g = g[(g["ban_count"] == 5) & (g["date"] >= "2024-10-01")].copy()
    a = attach_coach(g, c)
    for side in ("blue", "red"):
        cov = a[f"coach_{side}"].notna().mean()
        print(f"coach_{side} coverage: {cov:.3%} ({a[f'coach_{side}'].notna().sum()}/{len(a)})")
    both = a["coach_blue"].notna() & a["coach_red"].notna()
    print(f"both coaches present: {both.mean():.3%} ({both.sum()}/{len(a)})")
    print("distinct coaches:", len(set(a.coach_blue.dropna()) | set(a.coach_red.dropna())))
    print("games by year coverage:")
    a["year"] = a["gdate"].dt.year
    print(a.groupby("year").apply(lambda x: pd.Series({
        "n": len(x), "both_cov": ((x.coach_blue.notna()) & (x.coach_red.notna())).mean()
    })).to_string())
