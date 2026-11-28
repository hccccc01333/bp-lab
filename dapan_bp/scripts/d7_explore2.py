# -*- coding: utf-8 -*-
"""D7 exploration 2: multi-account games and camp_player_roles join feasibility.
READ-ONLY on all source data. stdout only."""
import os
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = os.path.join(ROOT, "dapan_bp", "data", "processed")
KPL = os.path.join(ROOT, "data", "processed")
peak = pd.read_parquet(os.path.join(BASE, "player_bp_peak.parquet"))
cpr = pd.read_parquet(os.path.join(KPL, "camp_player_roles.parquet"))

print("=" * 80)
print("### MULTI-ACCOUNT GAMES (battle_ts with >1 source_user_id)")
g = peak.groupby("battle_ts").agg(n_hash=("player_hash", "nunique"),
                                  n_user=("source_user_id", "nunique"))
multi = set(g[g.n_hash > 1].index)
sub = peak[peak.battle_ts.isin(multi)].copy()
print("games with >1 hash:", len(multi))
acct = (sub.groupby(["battle_ts", "player_hash"])
        .agg(acntCamp=("AcntCamp", "first"), master=("masterScore", "first"),
             won=("target_won", "first"), n_rows=("hero_id", "size"))
        .reset_index())
print("account-game rows:", len(acct))
print("acntCamp values:", acct.acntCamp.value_counts(dropna=False).to_dict())
per = acct.groupby("battle_ts").agg(n_acc=("player_hash", "size"),
                                    n_camp=("acntCamp", "nunique"),
                                    camps=("acntCamp", lambda s: tuple(sorted(s.dropna().unique()))))
print("per-game n_acc:", per.n_acc.value_counts().to_dict())
print("per-game n_camp:", per.n_camp.value_counts(dropna=False).to_dict())
print("per-game camp sets:", per.camps.astype(str).value_counts().head(10).to_dict())
both = per[per.n_camp == 2]
print(f"games with BOTH camps covered: {len(both)} ({len(both)/len(multi):.1%})")
if len(both):
    print("  both-camp master score pairs (first 10):")
    for ts in list(both.index)[:10]:
        x = acct[acct.battle_ts == ts][["player_hash", "acntCamp", "master", "won"]]
        print(ts, x.to_dict("records"))

print("\n" + "=" * 80)
print("### camp_player_roles structure")
rows_per = cpr.groupby("game_key").size()
print("game_keys:", len(rows_per), "rows:", len(cpr))
print("rows/game distribution:", rows_per.value_counts().sort_index().to_dict())
ph_per = cpr.groupby("game_key").player_hash.nunique()
print("distinct player_hash/game distribution:", ph_per.value_counts().sort_index().to_dict())
print("unique player_hash:", cpr.player_hash.nunique(), "len examples:",
      cpr.player_hash.dropna().head(3).tolist())
print("unique game_key:", cpr.game_key.nunique(), "len examples:",
      cpr.game_key.dropna().head(3).tolist())
print("camp values:", cpr.camp.value_counts(dropna=False).to_dict())
print("team values:", cpr.team.value_counts(dropna=False).to_dict())
print("event_time range:", cpr.event_time.min(), "..", cpr.event_time.max())
print("master_score nonnull:", cpr.master_score.notna().sum(),
      "quantiles:", cpr.master_score.quantile([0, .1, .5, .9, 1]).to_dict())
print("cpr file examples:", cpr.file.value_counts().head(5).to_dict())
print("unique files:", cpr.file.nunique())

print("\n" + "=" * 80)
print("### JOIN FEASIBILITY: hash overlap")
peak_hash = set(peak.player_hash.dropna().astype(str))
cpr_hash = set(cpr.player_hash.dropna().astype(str))
print("peak hashes:", len(peak_hash), "cpr hashes:", len(cpr_hash),
      "intersection:", len(peak_hash & cpr_hash))
print("peak user_id sample:", peak.source_user_id.dropna().head(3).tolist())
peak_user = set(peak.source_user_id.dropna().astype(str))
print("intersection peak.user_id with cpr.hash:", len(peak_user & cpr_hash))

print("\n-- game_key overlap")
fresh = pd.read_parquet(os.path.join(BASE, "peak_bp_fresh.parquet"))
fresh_gk = set(fresh.game_key.dropna().astype(str))
cpr_gk = set(cpr.game_key.dropna().astype(str))
print("fresh game_key sample:", list(fresh_gk)[:3])
print("cpr game_key sample:", list(cpr_gk)[:3])
print("intersection:", len(fresh_gk & cpr_gk))
peak_gamekeys = set(peak.gameSeq.astype(str) + "-" + peak.gameSvr.astype(str) + "-" + peak.relaySvr.astype(str))
print("peak composite gamekey sample:", list(peak_gamekeys)[:3])
print("intersection peak-composite with cpr.game_key:", len(peak_gamekeys & cpr_gk))

print("\n" + "=" * 80)
print("### Does cpr game_key appear anywhere in peak columns?")
for col in peak.columns:
    try:
        vals = set(peak[col].dropna().astype(str).unique())
    except Exception:
        continue
    inter = vals & cpr_gk
    if inter:
        print(f"  col {col}: overlap {len(inter)} values")

print("\n" + "=" * 80)
print("### cpr per-game camp coverage (does it have both teams' 10 players?)")
cc = cpr.groupby("game_key").agg(n=("player_hash", "size"), ncamp=("camp", "nunique"),
                                 nteam=("team", "nunique"),
                                 wins=("won", lambda s: tuple(sorted(s.dropna().unique()))))
print("ncamp distribution:", cc.ncamp.value_counts().to_dict())
print("nteam distribution:", cc.nteam.value_counts().to_dict())
print("won sets:", cc.wins.value_counts().head(6).to_dict())
