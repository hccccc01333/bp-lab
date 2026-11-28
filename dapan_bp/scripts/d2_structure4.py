# -*- coding: utf-8 -*-
"""D2 structure part 4: player_hash, prior variants, t_rank, win-rate distributions."""
import pandas as pd, numpy as np, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "dapan_bp" / "data" / "processed"
OUT = ROOT / "dapan_bp" / "reports" / "D2_structure4.txt"
lines=[]
def p(*a): lines.append(" ".join(str(x) for x in a))

df = pd.read_parquet(os.path.join(BASE,"player_bp_peak.parquet"))
df['game_key'] = df['gameSvr'].astype(str)+"_"+df['gameSeq'].astype(str)
d = df.drop_duplicates(['game_key','global_order'], keep='first').copy()
p("== player_hash ==")
p("nunique:", d.player_hash.nunique(), "rows", len(d))
ph = d.groupby('player_hash').agg(ngames=('game_key','nunique'), nrows=('game_key','size'), nhero=('hero_id','nunique'))
p(ph.describe().to_string())
p("per game player_hash nunique:", d.groupby('game_key').player_hash.nunique().value_counts().to_string())

p("\n== prior variants ==")
for f in ["dapan_prior.parquet","dapan_prior_20261105.parquet"]:
    t = pd.read_parquet(os.path.join(BASE,f))
    p(f, t.shape, list(t.columns))
p("csv cols:", list(pd.read_csv(os.path.join(BASE,"dapan_prior.csv"),nrows=2).columns))

prior = pd.read_parquet(os.path.join(BASE,"dapan_prior.parquet"))
p("\n== t_rank distributions ==")
for c in ['all_t_rank','peak_t_rank','top_t_rank','match_t_rank']:
    p(c, dict(prior[c].value_counts(dropna=False)))
p("\n== win rate distributions (nonnull) ==")
for c in ['all_win_rate','peak_win_rate','top_win_rate','match_win_rate']:
    s=prior[c].dropna()
    p(c, "n",len(s),"describe", {k:round(v,4) for k,v in s.describe().to_dict().items()})
p("\n== sample rows with prior rates sorted by peak_win_rate ==")
p(prior[['hero_id','hero_name','all_win_rate','all_pick_rate','all_ban_rate','peak_win_rate','peak_pick_rate','peak_ban_rate','peak_t_rank','kpl_role']].sort_values('peak_win_rate',ascending=False).head(15).to_string(index=False))

with open(OUT,"w",encoding="utf-8") as f: f.write("\n".join(lines))
print("written")
