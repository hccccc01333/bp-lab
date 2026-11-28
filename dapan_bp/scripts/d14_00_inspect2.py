# -*- coding: utf-8 -*-
"""D14 step 0b: stage / format details, read-only."""
import pandas as pd, numpy as np
BASE = 'D:/Projects/KPLBPagentRL/dapan_bp/data/processed/'
g = pd.read_parquet(BASE+'games.parquet')
g26 = g[g.year==2026].copy()
g26['month'] = g26.date.dt.month
print('=== 2026 stage x month crosstab')
print(pd.crosstab(g26.stage, g26.month).to_string())
print('\n=== ban_count values 2026:', g26.ban_count.value_counts(dropna=False).to_dict())
print('=== bo values:', g26.bo.value_counts(dropna=False).to_dict())
print('=== blue_has_first_pick:', g26.blue_has_first_pick.value_counts(dropna=False).to_dict())
print('=== league_id:', g26.league_id.value_counts(dropna=False).to_dict())
print('\n=== stage date ranges')
for s,sub in g26.groupby('stage'):
    print(f'{s:8s} n={len(sub):4d} {sub.date.min().date()} -> {sub.date.max().date()}')
print('\n=== sample columns for one 2026 row')
r = g26.iloc[100]
for c in ['battle_id','date','stage','game_no','game_index','bo','series_score_blue_before','series_score_red_before','ban_count','blue_has_first_pick','first_pick_team1','picks_blue','picks_red','bans_blue','bans_red','elo_diff_blue']:
    print(f'  {c}: {r[c]}')

# check parquet prior key coverage vs 2026 heroes
pr = pd.read_parquet(BASE+'dapan_prior.parquet')
heroes=set()
for _,r in g26.iterrows():
    heroes.update(int(x) for x in list(r.picks_blue)+list(r.picks_red)+list(r.bans_blue)+list(r.bans_red))
print('\n=== hero universe 2026:', len(heroes), 'prior covers:', len(heroes & set(pr.hero_id.astype(int))))
print('missing from prior:', sorted(heroes - set(pr.hero_id.astype(int)))[:30])

# KB ability columns with explicit decode
ab = pd.read_csv('D:/Projects/KPLBPagentRL/dapan_bp/data/kb/hero_abilities_official.csv')
ab.columns=[c.strip() for c in ab.columns]
print('\n=== ability cols repr:', [repr(c) for c in ab.columns])
print('diff col candidates:', [c for c in ab.columns if '难度' in c])
