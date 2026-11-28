# -*- coding: utf-8 -*-
"""D2 structure part 2: duplicate blocks, camp/team mapping, game-level winners."""
import pandas as pd, numpy as np, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "dapan_bp" / "data" / "processed"
OUT = ROOT / "dapan_bp" / "reports" / "D2_structure2.txt"
lines=[]
def p(*a): lines.append(" ".join(str(x) for x in a))

df = pd.read_parquet(os.path.join(BASE,"player_bp_peak.parquet"))
df['game_key'] = df['gameSvr'].astype(str)+"_"+df['gameSeq'].astype(str)

p("== duplicates: how many rows share (game_key, global_order)? ==")
dup = df.groupby(['game_key','global_order']).size()
p(dup.value_counts().sort_index().to_string())

p("\n== for a game with 40 rows, inspect source_user_id and whether hero blocks identical ==")
big = df.groupby('game_key').size()
g40 = big[big==40].index[0]
sub = df[df.game_key==g40].sort_values(['source_user_id','global_order'])
p(sub[['source_user_id','global_order','team','kind','order','hero_id','target_won','acntCamp','AcntCamp','winCamp']].to_string(index=False))

p("\n== team -> acntCamp mapping (does acntCamp mean the camp of 'team'?) ==")
p(pd.crosstab(df['team'], df['acntCamp'].fillna(-1)).to_string())
p("-- team -> AcntCamp --")
p(pd.crosstab(df['team'], df['AcntCamp'].fillna('NA')).to_string())

p("\n== target_won vs (winCamp==acntCamp) ==")
eq2 = (df['winCamp'].astype(str).str.replace('.0','',regex=False)==df['acntCamp'].astype(str).str.replace('.0','',regex=False))
p(pd.crosstab(df['target_won'].fillna(-1), eq2).to_string())

p("\n== which camp is blue? check winCamp vs team of winner: for each game, at pick rows, target_won by team ==")
# game-level: blue_win should be winCamp==camp(blue)
# Determine camp(blue) from acntCamp at blue rows
blue_camp = df[df.team=='blue'].groupby('game_key')['acntCamp'].agg(lambda s: s.dropna().mode().iloc[0] if len(s.dropna()) else np.nan)
red_camp  = df[df.team=='red'].groupby('game_key')['acntCamp'].agg(lambda s: s.dropna().mode().iloc[0] if len(s.dropna()) else np.nan)
p("blue camp mode distribution:", dict(blue_camp.value_counts(dropna=False)))
p("red camp mode distribution:", dict(red_camp.value_counts(dropna=False)))
win = df.groupby('game_key')['winCamp'].agg(lambda s: s.dropna().mode().iloc[0] if len(s.dropna()) else np.nan).astype(str).str.replace('.0','',regex=False)
bluewin = (win==blue_camp.astype(str).str.replace('.0','',regex=False))
p("blue win rate:", bluewin.mean(), "n=", bluewin.notna().sum())

p("\n== target_won consistency within game (should be constant) ==")
twn = df.groupby('game_key')['target_won'].nunique()
p(twn.value_counts().to_string())

with open(OUT,"w",encoding="utf-8") as f: f.write("\n".join(lines))
print("written")
