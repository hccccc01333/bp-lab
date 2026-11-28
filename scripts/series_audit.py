"""Audit series-level (BO5/BO7) signal in coach behaviour.

Path-b foundation: before building a series planner, measure whether series
state actually carries exploitable signal in historical coach behaviour.

Metrics (all from games.parquet, 2024-10 onward, ban_count == 5):

1.  cross-game denial: how often a ban targets a hero the OPPONENT picked
    (or won with) earlier in the same series, vs a matched null rate;
2.  own-used retire rate: bans on heroes our own side used earlier
    (fearless makes them unpickable for us -- a ban here is purely denial);
3.  score-state surprise: coach-action model rank (v12, October cache)
    bucketed by series score state (leading / even / trailing).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.paths import GAMES_PARQUET  # noqa: E402


def load_series(games: pd.DataFrame) -> list[list[pd.Series]]:
    series = []
    for _, grp in games.groupby("match_id", sort=False):
        grp = grp.sort_values("game_no")
        if len(grp) >= 3:
            series.append([row for _, row in grp.iterrows()])
    return series


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"))
    ap.add_argument("--out", type=Path, default=Path("reports/series_audit.json"))
    args = ap.parse_args()

    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    games = games.sort_values(["match_id", "game_no"])
    series_list = load_series(games)
    print(f"[data] {len(series_list)} series, {sum(len(s) for s in series_list)} games", flush=True)

    # ---- 1/2. cross-game denial on bans ----
    opp_used_ban = opp_used_win_ban = own_used_ban = 0
    total_bans_g2plus = 0
    opp_pool_sizes = []
    null_rates = []
    for ser in series_list:
        used = {"blue": set(), "red": set()}          # own picks so far
        used_wins = {"blue": set(), "red": set()}     # picks on winning games
        for gi, row in enumerate(ser):
            blue_bans = [int(x) for x in row.bans_blue]
            red_bans = [int(x) for x in row.bans_red]
            blue_picks = [int(x) for x in row.picks_blue]
            red_picks = [int(x) for x in row.picks_red]
            blue_win = int(row.blue_win) == 1
            if gi > 0:
                for side, bans, picks in (("blue", blue_bans, blue_picks),
                                          ("red", red_bans, red_picks)):
                    opp = "red" if side == "blue" else "blue"
                    for h in bans:
                        total_bans_g2plus += 1
                        pool = used[opp]
                        opp_pool_sizes.append(len(pool))
                        if pool:
                            null_rates.append(len(pool) / 124.0)
                        if h in pool:
                            opp_used_ban += 1
                            if h in used_wins[opp]:
                                opp_used_win_ban += 1
                        if h in used[side]:
                            own_used_ban += 1
            if blue_win:
                used_wins["blue"].update(blue_picks)
            else:
                used_wins["red"].update(red_picks)
            used["blue"].update(blue_picks)
            used["red"].update(red_picks)

    n_bans = max(total_bans_g2plus, 1)
    denial = {
        "bans_considered": total_bans_g2plus,
        "avg_opp_used_pool": float(np.mean(opp_pool_sizes)) if opp_pool_sizes else 0,
        "null_rate_if_random": float(np.mean(null_rates)) if null_rates else 0,
        "ban_opponent_used_rate": opp_used_ban / n_bans,
        "ban_opponent_used_won_rate": opp_used_win_ban / n_bans,
        "ban_own_used_rate": own_used_ban / n_bans,
    }

    # ---- 3. score-state surprise (October, v12 cache) ----
    surprise = None
    if args.cache.exists():
        from kplbp.env.draft import DraftState, HeroTable  # noqa: E402
        from kplbp.paths import HEROES_PARQUET  # noqa: E402

        blob = torch.load(args.cache, map_location="cpu", weights_only=False)
        d = blob["logits12"]["test"]
        oct_ = games[(games["date"] >= "2026-10-01") & (games["date"] < "2026-11-01")]
        heroes = pd.read_parquet(HEROES_PARQUET)
        spec_ids = sorted(int(h) for h in json.loads(
            Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
        table = HeroTable.from_frame(heroes, spec_ids)
        pos_of = {hid: i for i, hid in enumerate(table.hero_ids)}

        # replay the kpl template per game to tag each decision with its hero,
        # kind and series score diff; cache rows follow the same game/step order
        dec: list[tuple[int, str, int]] = []  # (table_pos, kind, own_minus_opp)
        for row in oct_.itertuples(index=False):
            arrs = {("ban", "blue"): [int(x) for x in row.bans_blue],
                    ("ban", "red"): [int(x) for x in row.bans_red],
                    ("pick", "blue"): [int(x) for x in row.picks_blue],
                    ("pick", "red"): [int(x) for x in row.picks_red]}
            # extract dropped whole games containing out-of-spec heroes; the
            # cache rows only cover games fully inside the 124-hero table
            if any(pos_of.get(int(h)) is None for arr in arrs.values() for h in arr):
                continue
            state = DraftState(
                hero_table=table, rules_ban_count=5, fearless=True,
                sequence_template="kpl", bo=int(row.bo), game_index=int(row.game_no),
                series_score_blue=int(row.series_score_blue_before or 0),
                series_score_red=int(row.series_score_red_before or 0),
            )
            bs, rs = int(row.series_score_blue_before or 0), int(row.series_score_red_before or 0)
            counters = {"blue": {"ban": 0, "pick": 0}, "red": {"ban": 0, "pick": 0}}
            for kind, side in state.sequence:
                arr = arrs[(kind, side)]
                idx = counters[side][kind]
                if idx >= len(arr):
                    break
                hid = arr[idx]
                counters[side][kind] = idx + 1
                own, opp = (bs, rs) if side == "blue" else (rs, bs)
                dec.append((pos_of[hid], kind, own - opp))

        n = min(len(dec), d.shape[0])
        if n == 0 or n != d.shape[0]:
            print(f"[warn] alignment mismatch: replay {len(dec)} vs cache {d.shape[0]}")
        order = d.argsort(dim=-1, descending=True)
        acts = torch.as_tensor([x[0] for x in dec[:n]])
        rk = ((order[:n] == acts.unsqueeze(1)).float().argmax(dim=1) + 1).tolist()
        buckets: dict[str, list[int]] = {"leading": [], "even": [], "trailing": []}
        for (_hid, kind, diff), r in zip(dec[:n], rk):
            if kind != "pick":
                continue
            b = "leading" if diff > 0 else ("trailing" if diff < 0 else "even")
            buckets[b].append(r)
        surprise = {}
        for b, rs in buckets.items():
            if rs:
                surprise[b] = {"n": len(rs), "median_rank": float(np.median(rs)),
                               "top3_rate": float(np.mean(np.asarray(rs) <= 3))}

    result = {"denial": denial, "score_state_surprise": surprise}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
