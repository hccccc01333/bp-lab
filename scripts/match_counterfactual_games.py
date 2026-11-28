"""Check whether scraped public games can match KPL lineups (10/10, 9/10, ...).

This is a FEASIBILITY / diagnostic script, not the final label builder.
It answers: given N public games with full lineups, how many 2026 KPL games
have a near-identical 10-hero matchup available in the current-version data?

Usage
-----
    python scripts/match_counterfactual_games.py
    python scripts/match_counterfactual_games.py --leagues 20260002 20260003 20260004
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kplbp.paths import GAMES_PARQUET, PROCESSED_DIR  # noqa: E402

PUBLIC = PROCESSED_DIR / "tyzy_public_games.parquet"
OUT = PROCESSED_DIR / "lineup_match_feasibility.parquet"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public", type=Path, default=PUBLIC)
    ap.add_argument("--leagues", nargs="*", default=["20260002", "20260003", "20260004"])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    public = pd.read_parquet(args.public)
    print(f"[match] public games={len(public)}")
    pub_sets = [frozenset(list(a) + list(b)) for a, b in zip(public.camp1_heroes, public.camp2_heroes)]
    pub_by_size: dict[int, list[int]] = {}
    for i, s in enumerate(pub_sets):
        pub_by_size.setdefault(len(s), []).append(i)
    print("[match] public set sizes:", {k: len(v) for k, v in pub_by_size.items()})

    games = pd.read_parquet(GAMES_PARQUET)
    games = games[games["league_id"].astype(str).isin(args.leagues)]
    games = games[games.picks_blue.map(lambda x: len(x) == 5) & games.picks_red.map(lambda x: len(x) == 5)]
    print(f"[match] KPL games={len(games)} leagues={args.leagues}")

    rows = []
    for row in games.itertuples(index=False):
        target = frozenset(list(row.picks_blue) + list(row.picks_red))
        best = 0
        best_idx = -1
        hist: Counter[int] = Counter()
        for i, s in enumerate(pub_sets):
            ov = len(target & s)
            hist[ov] += 1
            if ov > best:
                best, best_idx = ov, i
        rows.append(
            {
                "battle_id": row.battle_id,
                "date": row.date,
                "league_id": row.league_id,
                "n_overlap_max": best,
                "n_9plus": sum(v for k, v in hist.items() if k >= 9),
                "n_10": hist.get(10, 0),
                "best_public_game": (
                    public.iloc[best_idx].game_id if best_idx >= 0 else ""
                ),
            }
        )
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print("\n[match] max-overlap distribution:")
    print(df["n_overlap_max"].value_counts().sort_index(ascending=False).to_string())
    print(f"\n[match] games with >=9/10 overlap: {(df.n_overlap_max >= 9).sum()}/{len(df)}")
    print(f"[match] games with exact 10/10: {(df.n_overlap_max == 10).sum()}/{len(df)}")
    print(f"\n[match] wrote {args.out}")


if __name__ == "__main__":
    main()
