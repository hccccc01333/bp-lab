# -*- coding: utf-8 -*-
"""Check whether fresh target_won can be mapped to blue_win via overlapping peak games."""
import pandas as pd
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "dapan_bp" / "data" / "processed"
p = pd.read_parquet(BASE + "\\peak_bp_fresh.parquet")
p["gkey"] = p.game_key.str.split("-").str[0]
g = p.groupby("gkey").first()
print("fresh games", len(g), "target_won mean", g.target_won.mean())

q = pd.read_parquet(BASE + "\\player_bp_peak.parquet")
q = q[q.kind == "pick"].copy()
q["acntCamp"] = pd.to_numeric(q.acntCamp, errors="coerce")
q["winCamp"] = pd.to_numeric(q.winCamp, errors="coerce")
gq = q.groupby("gameSeq").agg(acntCamp=("acntCamp", "first"), winCamp=("winCamp", "first"),
                              target_won=("target_won", "first"), n=("gameSeq", "size"))
gq = gq[gq.n >= 5]
print("peak gameSeq", len(gq), "acntCamp dist", gq.acntCamp.value_counts(dropna=False).to_dict())

j = g.join(gq, how="inner", rsuffix="_peak")
print("overlap games", len(j))
print("target_won(fresh) vs target_won(peak):\n", pd.crosstab(j.target_won, j.target_won_peak))
j["blue_win"] = (j.winCamp == 1).astype(int)
print("target_won(fresh) vs blue_win(peak):\n", pd.crosstab(j.target_won, j.blue_win))
print("agreement rate:", (j.target_won == j.blue_win).mean())
sub = j[j.acntCamp == 1]
print("acntCamp==1 subset rate:", (sub.target_won == sub.blue_win).mean(), "n", len(sub))
sub2 = j[j.acntCamp == 2]
print("acntCamp==2 subset rate:", (sub2.target_won == sub2.blue_win).mean(), "n", len(sub2))
# consistency of acntCamp=1 => source is blue?
print("target_won(peak) vs blue_win:\n", pd.crosstab(j.target_won_peak, j.blue_win))
