# -*- coding: utf-8 -*-
"""D2: understand per-game BP structure, role vocabulary, camp semantics."""
import pandas as pd, numpy as np, os, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "dapan_bp" / "data" / "processed"
KB = ROOT / "dapan_bp" / "data" / "kb"
OUT = ROOT / "dapan_bp" / "reports" / "D2_structure.txt"

lines=[]
def p(*a):
    lines.append(" ".join(str(x) for x in a))

df = pd.read_parquet(os.path.join(BASE,"player_bp_peak.parquet"))
gk = ['gameSvr','gameSeq','relaySvr']  # candidate game key
# find unique game key: try gameSeq+gameSvr
df['game_key'] = df['gameSvr'].astype(str)+"_"+df['gameSeq'].astype(str)
p("rows", len(df), "games(gameSvr+gameSeq)", df['game_key'].nunique())
p("rows per game distribution:")
p(df.groupby('game_key').size().value_counts().to_string())

p("\n-- cross tab kind x phase --")
p(pd.crosstab(df['kind'],df['phase']).to_string())

p("\n-- global_order -> (team,kind,order,phase) mapping (first game) --")
g0 = df[df.game_key==df.game_key.iloc[0]].sort_values('global_order')
p(g0[['global_order','team','kind','order','phase','hero_id','hero_name']].to_string(index=False))

p("\n-- global_order x team x kind x phase : is it fixed across all games? --")
pat = df.groupby('global_order').agg(
    team=('team', lambda s: s.value_counts().index[0]),
    kinds=('kind', lambda s: s.value_counts().index[0]),
    order=('order', lambda s: s.value_counts().index[0]),
    phase=('phase', lambda s: s.value_counts().index[0]),
    n_team_variants=('team','nunique'), n_kind_variants=('kind','nunique'),
    n_order_variants=('order','nunique'), n_phase_variants=('phase','nunique'),
)
p(pat.to_string())

p("\n-- check team at each global_order: value counts --")
for go in range(20):
    s = df[df.global_order==go]
    p(go, "team:", dict(s['team'].value_counts()), "kind:", dict(s['kind'].value_counts()),
      "phase:", dict(s['phase'].value_counts()))

p("\n-- camp semantics --")
p("winCamp value counts:", dict(df['winCamp'].value_counts(dropna=False)))
p("AcntCamp value counts:", dict(df['AcntCamp'].value_counts(dropna=False)))
p("acntCamp value counts:", dict(df['acntCamp'].value_counts(dropna=False)))
p("target_won value counts:", dict(df['target_won'].value_counts(dropna=False)))
p("crosstab winCamp vs AcntCamp:")
p(pd.crosstab(df['winCamp'].fillna('NA'), df['AcntCamp'].fillna('NA')).to_string())
p("crosstab target_won vs (winCamp==AcntCamp):")
eq = (df['winCamp'].astype(str).str.replace('.0','',regex=False)==df['AcntCamp'].astype(str))
p(pd.crosstab(df['target_won'].fillna(-1), eq).to_string())

p("\n-- roles vocabulary --")
roles = pd.read_csv(os.path.join(KB,"hero_roles_133.csv"))
p("default_role counts:\n", roles['default_role'].value_counts().to_string())
p("kpl_role counts:\n", roles['kpl_role'].value_counts().to_string())
p("train_role counts:\n", roles['train_role'].value_counts().to_string())
p("confidence counts:\n", roles['confidence'].value_counts().to_string())

heroes = pd.read_parquet(os.path.join(BASE,"heroes.parquet"))
p("heroes.role counts:\n", heroes['role'].value_counts().to_string())

prior = pd.read_parquet(os.path.join(BASE,"dapan_prior.parquet"))
p("prior.peak_position sample:\n", prior['peak_position'].value_counts().head(20).to_string())
p("prior.kpl_role counts:\n", prior['kpl_role'].value_counts(dropna=False).to_string())

with open(OUT,"w",encoding="utf-8") as f:
    f.write("\n".join(lines))
print("written", OUT)
