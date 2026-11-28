"""Diagnose how much within-series roster overlap exists in KPL 2026 games.

Prints the distribution of the number of CHANGED heroes between any two games
in the same series, for the blue and red sides separately, plus the same
across different series of the same team.  This tells us whether any kind of
swap-based causal matching is feasible at all.
"""
from __future__ import annotations

import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from kplbp.paths import GAMES_PARQUET

LEAGUES_2026 = ("20260002", "20260003", "20260004")


def main() -> None:
    g = pd.read_parquet(GAMES_PARQUET)
    g = g[g.league_id.astype(str).isin(LEAGUES_2026)]
    g = g[g.picks_blue.map(lambda x: len(x) == 5) & g.picks_red.map(lambda x: len(x) == 5)]
    print(f"games={len(g)} series={g.match_id.nunique()}")

    within = Counter()
    across_team = Counter()
    # within-series: same teams and sides
    for _, s in g.groupby("match_id"):
        s = s.reset_index(drop=True)
        if len(s) < 2:
            continue
        for i, j in combinations(range(len(s)), 2):
            a, b = s.iloc[i], s.iloc[j]
            ba, bb = set(a.picks_blue), set(b.picks_blue)
            ra, rb = set(a.picks_red), set(b.picks_red)
            if ba == bb:
                within["blue_exact"] += 1
            if ra == rb:
                within["red_exact"] += 1
            within[f"blue_changed_{len(ba ^ bb) // 2}"] += 1
            within[f"red_changed_{len(ra ^ rb) // 2}"] += 1
            # one side changes exactly one hero, other side arbitrary
            if len(ba ^ bb) == 2:
                within["blue_1swap_any_opp"] += 1
            if len(ra ^ rb) == 2:
                within["red_1swap_any_opp"] += 1

    # across series, same team: group by team id across all games
    for tid, s in g.groupby("blue_team_id"):
        pairs = list(combinations(s.itertuples(), 2))
        for a, b in pairs:
            if a.match_id == b.match_id:
                continue
            changed = len(set(a.picks_blue) ^ set(b.picks_blue)) // 2
            across_team[f"changed_{changed}"] += 1

    print("\n--- WITHIN SERIES (both sides identical team matchup) ---")
    for k in sorted(within, key=lambda x: (x.split('_')[0], x)): 
        print(f"  {k}: {within[k]}")
    print("\n--- ACROSS SERIES, SAME TEAM (blue side) — changed hero count ---")
    for k in sorted(across_team, key=lambda x: int(x.split('_')[1])):
        if int(k.split('_')[1]) <= 3:
            print(f"  {k}: {across_team[k]}")


if __name__ == "__main__":
    main()
