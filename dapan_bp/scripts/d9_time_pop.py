# -*- coding: utf-8 -*-
"""D9 Audit 2: 91m snapshot time overlap + skill-tier (population) check.

91m table = 'last 30 days' snapshot dated 2026-11-09 -> ~2026-10-10..11-09.
Our labeled dapan games: 2026-10-18..11-19. Overlap window 10-18..11-09.
Check (a) whether reproduction differs in overlap vs post-snapshot games;
(b) whether high-masterScore (closer to 巅峰千强, the 91m population) games
    reproduce the 91m table better. Uses D3 baseline and table lane calibers.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from d3_common import OUT, json_dump, binom_test_two_sided
import d9_lane_audit as A

fresh = A.fresh.copy()
fresh["date"] = pd.to_datetime(fresh["date"])
SNAP = pd.Timestamp("2026-11-09")
fresh["window"] = np.where(fresh.date <= SNAP, "overlap_1018_1109", "post_1110_1119")
# game-level master_score -> tertiles
gms = fresh.groupby(fresh.game_id.str.rsplit("_", n=1).str[0]).master_score.first()
q1, q2 = gms.quantile([1/3, 2/3]).values
def tier(x):
    return "low" if x <= q1 else "high" if x >= q2 else "mid"
gms_tier = gms.map(tier)
fresh["tier"] = fresh.game_id.str.rsplit("_", n=1).str[0].map(gms_tier)

d3map = A.CALIBERS["d3_kpl_role_hybrid"]
tblmap = A.CALIBERS["table_lane_multi"]

def subset_report(teams, lmap, label):
    # reuse A.validate but on subset teams
    return A.validate(teams, lmap, label)

out = {"meta": {
    "snapshot_date_91m": "2026-11-09",
    "snapshot_window_approx": "2026-10-10..2026-11-09 (last 30 days)",
    "dapan_window": str(fresh.date.min().date()) + ".." + str(fresh.date.max().date()),
    "masterscore_tertile_cuts": [float(q1), float(q2)],
    "note": "91m table has no game IDs -> exact overlap games unidentifiable; "
            "each 91m pair n>=200, our <=~10 games per pair => contamination bound <5%",
    "n_games_by_window": fresh.groupby("window").game_id.nunique().to_dict(),
    "n_games_by_tier": fresh.groupby("tier").game_id.nunique().to_dict(),
}, "by_window": {}, "by_tier": {}}

for calname, lmap in [("d3_kpl_role", d3map), ("table_lane", tblmap)]:
    for w in ["overlap_1018_1109", "post_1110_1119"]:
        d = subset_report(fresh[fresh.window == w], lmap, f"{calname}|{w}")
        out["by_window"][f"{calname}|{w}"] = d
    for t in ["low", "mid", "high"]:
        d = subset_report(fresh[fresh.tier == t], lmap, f"{calname}|tier={t}")
        out["by_tier"][f"{calname}|tier={t}"] = d

json_dump(out, os.path.join(OUT, "findings", "D9_time_pop.json"))
for k, d in {**out["by_window"], **out["by_tier"]}.items():
    if d.get("n_entries", 0):
        print(f"{k:34s} n={d['n_entries']:4d} rate={d['rate']:.4f} CI={d['ci95']} "
              f"p={d['p_vs_050']} good={d['good_rate']} hard={d['hard_rate']} exp={d['expected_if_91m_true']}")
