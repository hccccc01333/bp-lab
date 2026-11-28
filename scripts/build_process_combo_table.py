"""Build a combo table whose value is an in-GAME process metric, not win/loss.

For each Tianyuan detail game we know both camps' 5-hero lineups and post-game
process stats (towers, economy, kills, dragons).  For every 2-hero combo in a
camp we record the camp's performance margin over the opponent.  Averaging over
all appearances gives a continuous "process value" per combo, in [0,1] to be
drop-in compatible with scripts/build_combo_counterfactual.py.

This tests whether continuous in-game outcome metrics carry a stronger expert-
alignment signal than the binary win-rate table (which gave r≈0.006 on outcome
and a modest deconfounded intercept on expert choice).

Outputs: data/processed/tyzy_combo_process.parquet
"""
from __future__ import annotations

import itertools
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from kplbp.paths import PROCESSED_DIR

IG = PROCESSED_DIR / "tyzy_ingame_camps.parquet"
COMBOS = PROCESSED_DIR / "tyzy_combo_winrates.parquet"
OUT = PROCESSED_DIR / "tyzy_combo_process.parquet"


def main() -> None:
    ig = pd.read_parquet(IG)
    combos = pd.read_parquet(COMBOS)
    pos_of = {}
    for r in combos.itertuples(index=False):
        pos_of[int(r.hero_a)] = int(r.pos_a)
        pos_of[int(r.hero_b)] = int(r.pos_b)

    # margins per camp: towers diff (primary), economy diff, kill diff
    games = {}
    for gid, grp in ig.groupby("game_id"):
        camps = {str(r.camp): r for r in grp.itertuples(index=False)}
        if len(camps) < 2:
            continue
        c1, c2 = camps["camp1"], camps["camp2"]
        games[gid] = (c1, c2)

    # towers margin in [0,1] via logistic-ish transform: towers/(towers+opp)
    acc: dict[frozenset, list[float]] = defaultdict(list)
    for gid, (c1, c2) in games.items():
        for camp, opp in ((c1, c2), (c2, c1)):
            t, ot = camp.towers, opp.towers
            if t is None or ot is None or (t + ot) == 0:
                continue
            process = float(t) / float(t + ot)  # 0..1, 0.5 = even
            for a, b in itertools.combinations(sorted(camp.lineup), 2):
                acc[frozenset((int(a), int(b)))].append(process)

    rows = []
    for key, vals in acc.items():
        a, b = sorted(key)
        if a not in pos_of or b not in pos_of:
            continue
        rows.append(
            {
                "hero_a": a, "hero_b": b,
                "pos_a": pos_of[a], "pos_b": pos_of[b],
                "win_rate": float(sum(vals) / len(vals)),  # drop-in: "value"
                "n_matches": len(vals),
            }
        )
    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    print(f"[process] combos={len(df)} from {len(games)} games; "
          f"n_matches median={df.n_matches.median():.0f} "
          f"min={df.n_matches.min()} max={df.n_matches.max()}")
    print(f"[process] value range=[{df.win_rate.min():.3f},{df.win_rate.max():.3f}], "
          f"mean={df.win_rate.mean():.3f}")


if __name__ == "__main__":
    main()
