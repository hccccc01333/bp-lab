# -*- coding: utf-8 -*-
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
p = pd.read_parquet(str(ROOT / "dapan_bp" / "data" / "processed" / "peak_bp_fresh.parquet"))
print("target_won per row:", p.target_won.value_counts().to_dict())
g = p.groupby("game_key").target_won.agg(["nunique", "first"])
print("games by constant target_won:", g.groupby(["nunique", "first"]).size().to_dict())
for val in [1, 0]:
    key = g[g["first"] == val].index[0]
    sub = p[p.game_key == key]
    print("\nGAME", key, "target_won", val)
    print(sub[["hero_id", "team", "kind", "target_won", "master_score"]].to_string(index=False))

# overlap with player_bp_peak games
q = pd.read_parquet(str(ROOT / "dapan_bp" / "data" / "processed" / "player_bp_peak.parquet"))
fresh_keys = set(p.game_key.unique())
pref = set(k.split("-")[0] for k in fresh_keys)
print("\nfresh game_key prefix sample:", list(pref)[:5])
for c in ["gameSeq", "battle_ts", "dtEventTime"]:
    vals = set(str(int(v)) for v in q[c].dropna().unique())
    print(c, "overlap with fresh prefix:", len(pref & vals))
full = set(str(k) for k in fresh_keys)
for c in ["gameSeq"]:
    vals = set(str(int(v)) for v in q[c].dropna().unique())
    print(c, "overlap with full fresh key:", len(full & vals))
