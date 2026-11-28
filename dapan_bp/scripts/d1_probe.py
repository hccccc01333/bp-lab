"""Quick probes: fresh-label mapping, time distribution, phase order, snapshot dates."""
import os
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = os.path.join(ROOT, "dapan_bp", "data", "processed")
d = pd.read_parquet(os.path.join(DATA, "player_bp_peak.parquet"))
f = pd.read_parquet(os.path.join(DATA, "peak_bp_fresh.parquet"))
a = pd.read_parquet(os.path.join(DATA, "dapan_prior.parquet"))
b = pd.read_parquet(os.path.join(DATA, "dapan_prior_20261105.parquet"))

print("=== fresh target_won vs peak winCamp on overlapping games ===")
fkeys = f["game_key"].unique()
fpre = {}
for k in fkeys:
    fpre.setdefault(int(k.split("-")[0]), []).append(k)
common = sorted(set(int(x) for x in d["battle_ts"].unique()) & set(fpre))
print("common games:", len(common))
recs = []
for ts in common:
    pk = d[d["battle_ts"] == ts]
    wc = pk["winCamp"].dropna()
    ac = pk["acntCamp"].dropna()
    tw = pk["target_won"].dropna()
    if len(wc) == 0: continue
    for k in fpre[ts]:
        ftw = f.loc[f["game_key"] == k, "target_won"].iloc[0]
        recs.append({"ts": ts, "winCamp1": int(float(wc.mode().iloc[0])),
                     "acntCamp": int(float(ac.mode().iloc[0])) if len(ac) else None,
                     "peak_tw": int(float(tw.mode().iloc[0])) if len(tw) else None,
                     "fresh_tw": int(ftw)})
r = pd.DataFrame(recs)
print(r.head(12).to_string())
if len(r):
    print("\nfresh_tw vs winCamp==1 agreement:", (r["fresh_tw"] == (r["winCamp1"] == 1).astype(int)).mean())
    print("fresh_tw vs peak_tw agreement:", (r["fresh_tw"] == r["peak_tw"]).mean())
    print("fresh_tw vs (acntCamp==winCamp) agreement:", (r["fresh_tw"] == (r["acntCamp"] == r["winCamp1"]).astype(int)).mean())

print("\n=== time distribution ===")
dts = pd.to_datetime(d["battle_ts"].dropna().unique(), unit="s", utc=True) + pd.Timedelta(hours=8)
print("peak games by date:")
print(pd.Series(dts.date).value_counts().sort_index().to_string())
fdate = f.drop_duplicates("game_key")["date"]
print("\nfresh games by date:")
print(fdate.value_counts().sort_index().to_string())

print("\n=== global_order -> phase/kind mapping (peak, dedup first 20 rows/game) ===")
mp = d.drop_duplicates("battle_ts").sort_values(["battle_ts", "global_order"])
print(mp.groupby("global_order").agg(phase=("phase", "first"), kind=("kind", "first"),
                                      team=("team", "first"), n=("phase", "size")).to_string())

print("\n=== dapan_prior snapshot dates ===")
for nm, x in [("dapan_prior", a), ("dapan_prior_20261105", b)]:
    print(nm)
    for c in [c for c in x.columns if "api_update_time" in c]:
        print("  ", c, x[c].value_counts(dropna=False).to_dict())
    # are the two snapshots actually different?
print("same hero_id sets:", set(a.hero_id) == set(b.hero_id))
diffs = []
for c in ["peak_win_rate","peak_pick_rate","peak_ban_rate","all_win_rate","top_win_rate"]:
    m = a[["hero_id", c]].merge(b[["hero_id", c]], on="hero_id", suffixes=("_new","_old"))
    dd = (m[c+"_new"] - m[c+"_old"]).abs()
    diffs.append((c, dd.mean(), dd.max(), dd.notna().sum()))
print("mean/max abs diff new vs old:", diffs)

print("\n=== t_rank value counts ===")
for nm, x in [("dapan_prior", a), ("dapan_prior_20261105", b)]:
    print(nm, {c: x[c].value_counts(dropna=False).to_dict() for c in x.columns if c.endswith("t_rank")})
