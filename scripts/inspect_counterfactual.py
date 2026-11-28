"""Inspect counterfactual labels for concrete KPL games.

Usage
-----
    python scripts/inspect_counterfactual.py --game 736117264_176_1735711624 --top 6
    python scripts/inspect_counterfactual.py --best-swaps 12   # strongest overall
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from kplbp.data.counterfactual import load_labels  # noqa: E402
from kplbp.paths import GAMES_PARQUET  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=str, default=None)
    parser.add_argument("--top", type=int, default=6)
    parser.add_argument("--best-swaps", type=int, default=0)
    args = parser.parse_args()

    labels = load_labels()
    games = pd.read_parquet(GAMES_PARQUET)
    name_map = dict(
        zip(
            pd.read_parquet("data/processed/tyzy_heroes.parquet").hero_id,
            pd.read_parquet("data/processed/tyzy_heroes.parquet").hero_name,
        )
    )

    if args.best_swaps:
        top = labels.nlargest(args.best_swaps, "delta_value")
        print("[best] strongest beneficial swaps in the label set:")
        for r in top.itertuples():
            print(
                f"  {r.date.date()} {r.position_name} "
                f"{name_map.get(r.original_hero_id, r.original_hero_id)} -> "
                f"{name_map.get(r.candidate_hero_id, r.candidate_hero_id)} "
                f"delta={r.delta_value:+.4f} n={r.n_syn + r.n_cnt}"
            )
        return

    if args.game is None:
        args.game = str(games.iloc[-1].battle_id)
    game = games[games.battle_id.astype(str) == str(args.game)]
    if game.empty:
        raise SystemExit(f"game {args.game} not found")
    g = game.iloc[0]
    print(f"game {g.battle_id} {g.date} {g.blue_team} vs {g.red_team} blue_win={g.blue_win}")
    print("  blue:", [name_map.get(h, h) for h in g.picks_blue])
    print("  red :", [name_map.get(h, h) for h in g.picks_red])
    sub = labels[labels.battle_id == args.game]
    for side in ("blue", "red"):
        s = sub[sub.side == side]
        print(f"\n--- {side} side ---")
        for pos in range(5):
            p = s[s.position == pos]
            if p.empty:
                continue
            best = p.nlargest(args.top, "delta_value")
            worst = p.nsmallest(args.top, "delta_value")
            fname = name_map.get(int(p.iloc[0].original_hero_id), "?")
            print(f"  {p.iloc[0].position_name} current={fname}")
            print(
                "    beneficial: "
                + ", ".join(
                    f"{name_map.get(r.candidate_hero_id, r.candidate_hero_id)}({r.delta_value:+.3f})"
                    for r in best.itertuples()
                )
            )
            print(
                "    harmful   : "
                + ", ".join(
                    f"{name_map.get(r.candidate_hero_id, r.candidate_hero_id)}({r.delta_value:+.3f})"
                    for r in worst.itertuples()
                )
            )


if __name__ == "__main__":
    main()
