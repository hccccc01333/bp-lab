# -*- coding: utf-8 -*-
"""D2 structure part 3: win mapping, prior coverage, data quality."""
import pandas as pd, numpy as np, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "dapan_bp" / "data" / "processed"
OUT = ROOT / "dapan_bp" / "reports" / "D2_structure3.txt"
lines=[]
def p(*a): lines.append(" ".join(str(x) for x in a))

df = pd.read_parquet(os.path.join(BASE,"player_bp_peak.parquet"))
df['game_key'] = df['gameSvr'].astype(str)+"_"+df['gameSeq'].astype(str)
d = df.drop_duplicates(['game_key','global_order'], keep='first').copy()
p("dedup rows", len(d), "games", d.game_key.nunique())

# camp->team
p("\n== blue_win assuming camp1=blue ==")
g = d.groupby('game_key').agg(winCamp=('winCamp', lambda s: s.dropna().mode().iloc[0] if len(s.dropna()) else np.nan))
wc = g['winCamp'].astype(str).str.replace('.0','',regex=False)
p("winCamp counts:", dict(wc.value_counts(dropna=False)))
p("blue_win (camp1) rate:", (wc=='1').mean())

p("\n== gameresult vs target_won ==")
p(pd.crosstab(d['gameresult'].fillna(-1), d['target_won'].fillna(-1)).to_string())
p("\n== per game target_won consistency after dedup ==")
p(d.groupby('game_key')['target_won'].nunique().value_counts().to_string())
p("per game acntCamp consistency:", d.groupby('game_key')['acntCamp'].nunique().value_counts().to_string())

p("\n== masterScore missingness by game ==")
ms = d.groupby('game_key')['masterScore'].nunique()
p("games with masterScore all-NaN:", (ms==0).sum(), "of", len(ms))
p("\n== source_user per game after dedup ==")
p(d.groupby('game_key')['source_user_id'].nunique().value_counts().to_string())

prior = pd.read_parquet(os.path.join(BASE,"dapan_prior.parquet"))
fresh = pd.read_parquet(os.path.join(BASE,"peak_bp_fresh.parquet"))
heroes = pd.read_parquet(os.path.join(BASE,"heroes.parquet"))
hp = set(df.hero_id.dropna().astype(int)); pp = set(prior.hero_id.astype(int))
p("\n== hero coverage ==")
p("peak heroes:", len(hp), "prior heroes:", len(pp), "peak∩prior:", len(hp&pp))
p("peak-only (not in prior):", sorted(hp-pp))
p("prior peak_ban_rate non-null:", prior.peak_ban_rate.notna().sum(), "peak_pick_rate non-null:", prior.peak_pick_rate.notna().sum())
p("peak_ban_rate describe:", prior.peak_ban_rate.describe().to_dict())
p("peak_pick_rate describe:", prior.peak_pick_rate.describe().to_dict())

p("\n== fresh vs peak overlap ==")
p("fresh games", fresh.game_key.nunique(), "rows", len(fresh))
p("fresh heroes", fresh.hero_id.nunique(), "peak heroes", len(hp))
p("fresh hero ids not in peak:", sorted(set(fresh.hero_id)-hp)[:40])

# prior all_* coverage vs peak
p("\n== prior all_ rates availability ==")
for c in ['all_ban_rate','all_pick_rate','all_win_rate','peak_win_rate','peak_pick_rate','peak_ban_rate','top_ban_rate','match_ban_rate']:
    p(c, "nonnull", prior[c].notna().sum(), "mean", round(prior[c].mean(),4))

with open(OUT,"w",encoding="utf-8") as f: f.write("\n".join(lines))
print("written")
