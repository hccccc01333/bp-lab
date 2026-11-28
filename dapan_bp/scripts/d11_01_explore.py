# -*- coding: utf-8 -*-
"""D11 step 1: establish game-level table, check batch keys and train/test split."""
import os, sys
import numpy as np
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "dapan_bp" / "data" / "processed"
d = pd.read_parquet(os.path.join(BASE, "player_bp_peak.parquet"))

# local date UTC+8, consistent with d1_common.py
d["date"] = (pd.to_datetime(d.battle_ts, unit="s", utc=True)
             + pd.Timedelta(hours=8)).dt.date.astype(str)
d["gkey3"] = d.gameSeq.astype(str) + "-" + d.gameSvr.astype(str) + "-" + d.relaySvr.astype(str)
d["gkey2"] = d.gameSvr.astype(str) + "_" + d.gameSeq.astype(str)

print("rows", len(d))
print("distinct battle_ts", d.battle_ts.nunique())
print("distinct gkey2", d.gkey2.nunique())
print("distinct gkey3", d.gkey3.nunique())
print("distinct date", sorted(d.date.unique()))
print("date value counts (rows):")
print(d.date.value_counts().sort_index().to_string())

# within battle_ts: how many source_user / player_hash
g = d.groupby("battle_ts")
print("\n# source_user_id per battle_ts:", g.source_user_id.nunique().value_counts().sort_index().to_dict())
print("# player_hash per battle_ts:", g.player_hash.nunique().value_counts().sort_index().to_dict())
print("# gkey3 per battle_ts:", g.gkey3.nunique().value_counts().sort_index().to_dict())

# game-level table: one row per battle_ts, account fields from first 20 rows (as d1_common)
recs = []
for ts, grp in g:
    recs.append({
        "battle_ts": ts,
        "date": grp.date.iloc[0],
        "gkey3": grp.gkey3.iloc[0],
        "gkey2": grp.gkey2.iloc[0],
        "n_rows": len(grp),
        "n_user": grp.source_user_id.nunique(),
        "n_hash": grp.player_hash.nunique(),
        "n_go": grp.global_order.nunique(),
        "source_user_id": grp.source_user_id.dropna().iloc[0] if grp.source_user_id.notna().any() else None,
        "source_role_id": grp.source_role_id.dropna().iloc[0] if grp.source_role_id.notna().any() else None,
        "player_hash": grp.player_hash.dropna().iloc[0] if grp.player_hash.notna().any() else None,
        "masterScore": grp.masterScore.dropna().mean() if grp.masterScore.notna().any() else np.nan,
        "acntCamp": (int(float(grp.acntCamp.mode().iloc[0])) if grp.acntCamp.notna().any() else np.nan),
        "winCamp": (int(float(pd.to_numeric(grp.winCamp, errors="coerce").mode().iloc[0]))
                    if pd.to_numeric(grp.winCamp, errors="coerce").notna().any() else np.nan),
        "target_won": (int(float(grp.target_won.mode().iloc[0])) if grp.target_won.notna().any() else np.nan),
        "pvpType": grp.pvpType.iloc[0], "battleType": grp.battleType.iloc[0],
        "gameSvr": grp.gameSvr.iloc[0], "gameSeq": grp.gameSeq.iloc[0],
        "relaySvr": grp.relaySvr.iloc[0], "battle_index": grp.battle_index.iloc[0],
        "bp_complete": grp.bp_complete.iloc[0],
    })
gm = pd.DataFrame(recs)
gm["y"] = (gm.winCamp == 1).astype(float)
gm["seg"] = np.where(gm.date < "2026-11-01", "train", "test")
print("\n=== GAME LEVEL ===", len(gm), "games")
print("n_rows distribution:", gm.n_rows.value_counts().sort_index().to_dict())
print("n_user dist:", gm.n_user.value_counts().sort_index().to_dict())
print("n_go dist (should be 20):", gm.n_go.value_counts().sort_index().to_dict())
print("dup by gkey2:", gm.gkey2.duplicated().sum(), "dup by gkey3:", gm.gkey3.duplicated().sum())

print("\n=== SPLIT ===")
for seg, s in gm.groupby("seg"):
    print(seg, "n=", len(s), "date", s.date.min(), "..", s.date.max(),
          "| distinct user", s.source_user_id.nunique(),
          "| distinct hash", s.player_hash.nunique(),
          "| distinct gkey2", s.gkey2.nunique(),
          "| target_won rate", round(s.target_won.mean(), 4),
          "| y(camp1 win) rate", round(s.y.mean(), 4),
          "| masterScore mean/sd/n", round(s.masterScore.mean(),1), round(s.masterScore.std(),1), s.masterScore.notna().sum(),
          "| pvpType", s.pvpType.unique(), "battleType", s.battleType.unique())
print("\nOVERALL target_won rate", round(gm.target_won.mean(),4), "n=", gm.target_won.notna().sum())
