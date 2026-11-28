# -*- coding: utf-8 -*-
"""D14 step 0: inspect data schemas needed for feature expansion. Read-only on sources."""
import pandas as pd, numpy as np
BASE = 'D:/Projects/KPLBPagentRL/dapan_bp/data/processed/'
KB = 'D:/Projects/KPLBPagentRL/dapan_bp/data/kb/'

g = pd.read_parquet(BASE+'games.parquet')
print('=== games.parquet shape', g.shape)
print('columns:', list(g.columns))
print(g.dtypes.to_string())
print('\nhead rows (selected):')
cols = [c for c in ['battle_id','year','date','stage','season','picks_blue','picks_red','bans_blue','bans_red','blue_win','elo_diff_blue'] if c in g.columns]
print(g[cols].head(3).to_string())
g26 = g[g.year==2026]
print('\n2026 games:', len(g26), 'date range', g26.date.min(), g26.date.max())
for c in ['stage','season','split','group']:
    if c in g26.columns:
        print(f'  {c} value counts:\n{g26[c].value_counts(dropna=False).to_string()}')

print('\n=== dapan_prior.parquet')
pr = pd.read_parquet(BASE+'dapan_prior.parquet')
print('shape', pr.shape, 'columns:', list(pr.columns))
print(pr.dtypes.to_string())
print(pr.head(5).to_string())

print('\n=== dapan_prior_20261105.parquet')
pr2 = pd.read_parquet(BASE+'dapan_prior_20261105.parquet')
print('shape', pr2.shape, 'columns:', list(pr2.columns))
print(pr2.head(3).to_string())

print('\n=== KB abilities')
ab = pd.read_csv(KB+'hero_abilities_official.csv')
ab.columns=[c.strip() for c in ab.columns]
print('shape', ab.shape, 'columns:', list(ab.columns))
print(ab.head(3).to_string())

print('\n=== KB capabilities')
cp = pd.read_csv(KB+'hero_capabilities_133.csv')
print('shape', cp.shape, 'columns:', list(cp.columns))
print(cp.head(3).to_string())

print('\n=== heroes.parquet')
h = pd.read_parquet(BASE+'heroes.parquet')
print('shape', h.shape, 'columns:', list(h.columns))
print(h.head(3).to_string())
