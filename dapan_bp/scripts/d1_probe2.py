"""Probe 2: phase/global_order mapping, masterScore/player_hash coverage per game."""
import os
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = os.path.join(ROOT, "dapan_bp", "data", "processed")
d = pd.read_parquet(os.path.join(DATA, "player_bp_peak.parquet"))

# one BP record per game = first 20 rows by battle_ts then global_order
d = d.sort_values(["battle_ts", "global_order"], kind="stable")
first = d.groupby("battle_ts", sort=False).head(20)
print("games after taking first 20 rows:", first["battle_ts"].nunique())

print("\n=== global_order -> (phase, kind, team) ===")
mp = (first.groupby("global_order")
      .agg(phase=("phase", lambda s: s.mode().iloc[0]),
           kind=("kind", lambda s: s.mode().iloc[0]),
           team=("team", lambda s: s.mode().iloc[0]),
           nphase=("phase", lambda s: s.nunique()),
           n=("phase", "size")))
print(mp.to_string())

print("\n=== phase x kind counts ===")
print(pd.crosstab(first["phase"], first["kind"]).to_string())

print("\n=== per-game 5 picks per team check ===")
pk = first[first["kind"] == "pick"]
cnt = pk.groupby(["battle_ts", "team"]).size().unstack(fill_value=0)
print(cnt.describe().to_string())
print("games with !=5 picks for either team:", ((cnt != 5).any(axis=1)).sum())

print("\n=== masterScore / player_hash per game ===")
gg = first.groupby("battle_ts")
print("games with masterScore non-null:", gg["masterScore"].apply(lambda s: s.notna().any()).sum())
print("masterScore nunique per game:", gg["masterScore"].nunique().value_counts().head().to_dict())
print("games with 1 player_hash:", (gg["player_hash"].nunique() == 1).sum(), "/", gg.ngroups)
# Does masterScore differ by acntCamp team? (skill of scraper's team)
ms = gg.agg(ms=("masterScore", "mean"), ac=("acntCamp", "first"), wc=("winCamp", "first"),
            tw=("target_won", "first"), ph=("player_hash", "first"), ms_n=("masterScore", "count"))
print("masterScore by winCamp: camp1", ms[ms["wc"] == 1]["ms"].mean(),
      " camp2", ms[ms["wc"] == 2]["ms"].mean())
print("masterScore std:", ms["ms"].std(), "n:", ms["ms"].notna().sum())
# correlation of masterScore with target_won (account perspective) - expect positive (skill)
print("corr(masterScore, target_won):", ms[["ms", "tw"]].corr().iloc[0, 1])
# does masterScore predict winCamp==1? (should be ~0 if camp assignment random)
print("corr(masterScore, winCamp==1):", ms.assign(w1=(ms["wc"] == 1).astype(int))[["ms", "w1"]].corr().iloc[0, 1])
print("\nplayer_hash games per player:")
pcounts = first.drop_duplicates("battle_ts").groupby("player_hash").size()
print(pcounts.describe().to_string())
print("players with >=3 games:", (pcounts >= 3).sum(), " >=5:", (pcounts >= 5).sum())
