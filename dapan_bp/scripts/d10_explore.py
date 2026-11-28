# -*- coding: utf-8 -*-
"""D10 exploration: dedup, player distribution, KPL window, ban universe. Read-only."""
import os
import numpy as np
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

B = ROOT / "dapan_bp" / "data" / "processed"

# ---- peak ----
q = pd.read_parquet(B + r"\player_bp_peak.parquet")
print("PEAK raw rows", len(q), "battle_ts unique", q.battle_ts.nunique())
print("kind counts", q.kind.value_counts().to_dict())
# dedup like D2
key = ["gameSvr", "gameSeq", "global_order"]
d = q.drop_duplicates(key)
print("dedup rows", len(d), "games(ts)", d.battle_ts.nunique(),
      "games(gameSvr+gameSeq)", d.groupby(["gameSvr", "gameSeq"]).ngroups)
print("source_user_id unique(raw)", q.source_user_id.nunique(),
      "nunique(dedup)", d.source_user_id.nunique())
print("source_role_id unique(dedup)", d.source_role_id.nunique())
vc = d.source_user_id.value_counts()
print("top10 source_user_id game-row counts", vc.head(10).to_dict())
print("rows per source_user_id quantiles", vc.quantile([.5, .9, .99, 1]).to_dict())
# number of distinct games per source_user_id
g = d.groupby("source_user_id").battle_ts.nunique().sort_values(ascending=False)
print("games per source_user_id top10", g.head(10).to_dict(), "median", g.median())
print("players with >=1 game", len(g), "with >=2", (g >= 2).sum(), "with >=5", (g >= 5).sum())
# date range
dt = pd.to_datetime(d.battle_ts, unit="s", utc=True) + pd.Timedelta(hours=8)
print("peak date range", dt.min(), dt.max())
# ban hero universe
bans = d[d.kind == "ban"]
print("peak ban rows(dedup)", len(bans), "unique ban heroes", bans.hero_id.nunique())
print("peak ban hero counts top15", bans.hero_id.value_counts().head(15).to_dict())

# ---- fresh ----
f = pd.read_parquet(B + r"\peak_bp_fresh.parquet")
print("\nFRESH rows", len(f), "games", f.game_key.nunique(), "dates", f.date.nunique(),
      f.date.min(), f.date.max())
fb = f[f.kind == "ban"]
print("fresh ban rows", len(fb), "unique ban heroes", fb.hero_id.nunique())
print("games per day quantiles", f.groupby("date").game_key.nunique().quantile([0,.1,.5,.9,1]).to_dict())
print("top15 fresh ban heroes", fb.hero_id.value_counts().head(15).to_dict())

# ---- KPL ----
k = pd.read_parquet(B + r"\games.parquet")
k["date"] = pd.to_datetime(k.date)
print("\nKPL rows", len(k), "date range", k.date.min(), k.date.max())
ko = k[(k.date >= "2026-10-18") & (k.date <= "2026-10-27")]
print("KPL in overlap 10-18..10-27:", len(ko), "games, days", ko.date.nunique())
print("KPL games per day(overlap)", ko.groupby(ko.date.dt.date).size().to_dict())
print("KPL games in 2026:", (k.date.dt.year == 2026).sum())
k25 = k[k.date >= "2025-01-01"]
print("KPL 2025+ games:", len(k25))
# ban cluster presence in KPL
cluster = [517,157,503,156,186,193,523,527]
for hid in cluster:
    def br(df):
        nb = sum((hid in (list(x) if isinstance(x,(list,np.ndarray)) else [])) for x in df.bans_blue) + \
             sum((hid in (list(x) if isinstance(x,(list,np.ndarray)) else [])) for x in df.bans_red)
        return nb, len(df)
    n_all, N_all = br(k); n25, N25 = br(k25); n_ov, N_ov = br(ko)
    nf = (fb.hero_id == hid).sum(); Nf = len(fb)
    print(f"  hero {hid}: KPL_all {n_all}/{N_all}={n_all/N_all:.3f}  2025+ {n25}/{N25}={n25/N25:.3f}  "
          f"overlap {n_ov}/{N_ov}={n_ov/N_ov if N_ov else 0:.3f}  fresh-banshare {nf}/{Nf}={nf/Nf:.5f}")
