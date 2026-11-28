# -*- coding: utf-8 -*-
"""D7 exploration: schemas + distributions of source_user_id / player_hash / camps.
READ-ONLY on all source data. Prints to stdout only (no data files written)."""
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = os.path.join(ROOT, "dapan_bp", "data", "processed")
KPLBASE = os.path.join(ROOT, "data", "processed")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)

def show(name, df):
    print("\n" + "=" * 80)
    print(f"### {name}: shape={df.shape}")
    print("columns:", list(df.columns))
    print(df.dtypes.to_string())
    print("--- head(3) ---")
    print(df.head(3).to_string())
    print("-" * 40)

peak = pd.read_parquet(os.path.join(BASE, "player_bp_peak.parquet"))
fresh = pd.read_parquet(os.path.join(BASE, "peak_bp_fresh.parquet"))
prior = pd.read_parquet(os.path.join(BASE, "dapan_prior.parquet"))
heroes = pd.read_parquet(os.path.join(BASE, "heroes.parquet"))
cpr = pd.read_parquet(os.path.join(KPLBASE, "camp_player_roles.parquet"))

show("player_bp_peak", peak)
show("peak_bp_fresh", fresh)
show("dapan_prior", prior)
show("heroes", heroes)
show("camp_player_roles (KPL, read-only)", cpr)

print("\n" + "#" * 80)
print("### KEY DISTRIBUTIONS (player_bp_peak)")
for c in ["source_user_id", "player_hash", "AcntCamp", "winCamp", "target_won",
          "team", "kind", "masterScore", "gameSeq", "gameSvr", "relaySvr"]:
    if c not in peak.columns:
        print(f"[missing] {c}")
        continue
    s = peak[c]
    print(f"\n-- {c}: dtype={s.dtype}, nonnull={s.notna().sum()}, nunique={s.nunique()}")
    if s.nunique() <= 12:
        print(s.value_counts(dropna=False).to_string())
    elif pd.api.types.is_numeric_dtype(s):
        print("  quantiles:", s.dropna().quantile([0, .01, .1, .5, .9, .99, 1]).to_dict())
    else:
        print("  top values:", s.value_counts(dropna=False).head(5).to_dict())

print("\n" + "#" * 80)
print("### HASH / USER LEVEL STRUCTURE")
print("distinct source_user_id:", peak.source_user_id.nunique())
print("distinct player_hash:", peak.player_hash.nunique())
print("rows:", len(peak))
# per game: how many distinct hashes / users
g = peak.groupby("battle_index" if "battle_index" in peak.columns else "battle_ts")
for key in (["battle_index"] if "battle_index" in peak.columns else []) + ["battle_ts"]:
    if key not in peak.columns:
        continue
    per = peak.groupby(key).agg(
        n_hash=("player_hash", "nunique"),
        n_user=("source_user_id", "nunique"),
        n_rows=("player_hash", "size"),
        n_camp_hash=("AcntCamp", "nunique"),
    )
    print(f"\n-- per {key}: games={len(per)}")
    print("   n_hash distribution:", per.n_hash.value_counts().sort_index().to_dict())
    print("   n_user distribution:", per.n_user.value_counts().sort_index().to_dict())
    print("   n_camp_hash distribution:", per.n_camp_hash.value_counts().sort_index().to_dict())

# per hash: how many games / camps
ph = peak.groupby("player_hash").agg(
    n_games=("battle_index" if "battle_index" in peak.columns else "battle_ts", "nunique"),
    n_camps=("AcntCamp", "nunique"),
    n_users=("source_user_id", "nunique"),
    n_rows=("player_hash", "size"),
)
print("\n-- per player_hash: hashes=", len(ph))
print("   n_games distribution (top):", ph.n_games.value_counts().sort_index().head(20).to_dict())
print("   n_camps distribution:", ph.n_camps.value_counts().sort_index().to_dict())
print("   n_users distribution:", ph.n_users.value_counts().sort_index().to_dict())
print("   median games per hash:", ph.n_games.median())
print("   hash appearing in >1 camp:", int((ph.n_camps > 1).sum()))

print("\n" + "#" * 80)
print("### camp_player_roles join keys")
print("cpr columns:", list(cpr.columns))
for c in cpr.columns:
    if any(k in c.lower() for k in ("hash", "user", "openid", "acnt", "role", "seq", "svr")):
        print(f"  {c}: dtype={cpr[c].dtype}, nunique={cpr[c].nunique()}, sample={cpr[c].dropna().head(3).tolist()}")
