# -*- coding: utf-8 -*-
"""D2 exploration: schemas, date ranges, cardinalities. Read-only on data."""
import pandas as pd, numpy as np, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "dapan_bp" / "data" / "processed"
KB = ROOT / "dapan_bp" / "data" / "kb"

def show(name, df, n=5):
    print("="*80)
    print(f"### {name}  shape={df.shape}")
    print("columns:", list(df.columns))
    print(df.dtypes.to_string())
    print("-- head --")
    print(df.head(n).to_string())
    print("-- nulls --")
    print(df.isna().sum().to_string())

for f in ["player_bp_peak.parquet","peak_bp_fresh.parquet","dapan_prior.parquet",
          "heroes.parquet","games.parquet"]:
    df = pd.read_parquet(os.path.join(BASE,f))
    show(f, df)

roles = pd.read_csv(os.path.join(KB,"hero_roles_133.csv"))
show("hero_roles_133.csv", roles)

print("="*80)
print("### masterScore describe (peak)")
df = pd.read_parquet(os.path.join(BASE,"player_bp_peak.parquet"))
print(df['masterScore'].describe(percentiles=[.1,.25,.5,.75,.9]).to_string())
print("battle_ts range:", df['battle_ts'].min(), df['battle_ts'].max())
for c in ['kind','order','team','phase','global_order','team_ban_cnt','target_won','winCamp','AcntCamp','bp_complete','battle_index','gameSeq']:
    if c in df.columns:
        print(f"-- {c}: nunique={df[c].nunique()} vals=", sorted(df[c].dropna().unique())[:30])

print("="*80)
print("### peak_bp_fresh date range")
f2 = pd.read_parquet(os.path.join(BASE,"peak_bp_fresh.parquet"))
print("date range:", f2['date'].min(), f2['date'].max())
print("master_score:", f2['master_score'].describe(percentiles=[.1,.5,.9]).to_string())
for c in ['kind','team','target_won']:
    print(f"-- {c}: nunique={f2[c].nunique()} vals=", sorted(f2[c].dropna().unique())[:20])
