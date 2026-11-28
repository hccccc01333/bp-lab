# -*- coding: utf-8 -*-
"""D3 addendum: is 2976 games enough to conclude non-transfer? Power analysis."""
from __future__ import annotations
import sys, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, 'D:/Projects/KPLBPagentRL/dapan_bp/scripts')
from d3_common import (load_kpl_teams, load_fresh_labeled, mine_combos,
                       hero_marginals, json_dump, OUT)

kpl = load_kpl_teams()
fresh = load_fresh_labeled()
kb_marg = hero_marginals(fresh)

def build(teams, min_n):
    marg = hero_marginals(teams)
    return {tuple(c['ids']): c for (sz, ids), c in
            mine_combos(teams, sizes=(2,), min_n=min_n, marginal=marg).items() if sz == 2}

lib26 = build(kpl[kpl.year == 2026], 12)
strong = [(ids, c) for ids, c in lib26.items() if c['lift_member'] >= 0.1]

rows = []
for ids, c in strong:
    mask = fresh.picks.apply(lambda p: set(ids).issubset(set(p)))
    sub = fresh[mask]
    n = len(sub)
    if n == 0 or not all(i in kb_marg for i in ids):
        continue
    w = int(sub.win.sum())
    rows.append(dict(ids=ids, n=n, wr=w/n, member_mean=float(np.mean([kb_marg[i] for i in ids])),
                     lift=w/n - float(np.mean([kb_marg[i] for i in ids])),
                     kpl_wr=float(c['wr'])))
t = pd.DataFrame(rows)

out = {'meta': {'fresh_labeled_games': int(fresh.game_id.str.rsplit('_',n=1).str[0].nunique()),
                'fresh_total_games': 4688,
                'why_only_2976': '4688 fresh games lack TRUE team-win; target_won is account-view, cannot substitute',
                'n_strong_2026': len(strong), 'n_with_fresh_obs': len(t)}}
out['per_combo_n'] = dict(mean=round(float(t.n.mean()),1), median=round(float(t.n.median()),1),
                          q25=round(float(t.n.quantile(.25)),1), q75=round(float(t.n.quantile(.75)),1),
                          min=int(t.n.min()), max=int(t.n.max()),
                          frac_below_30=round(float((t.n < 30).mean()),4))

# aggregate lift CI (game-clustered combo bootstrap)
rng = np.random.default_rng(42)
boots = np.array([t.iloc[rng.integers(0, len(t), len(t))].lift.mean() for _ in range(5000)])
out['aggregate_lift'] = dict(point=round(float(t.lift.mean()),4),
                             ci95=[round(float(np.quantile(boots,.025)),4), round(float(np.quantile(boots,.975)),4)],
                             total_decisions=int(t.n.sum()))

# corr KPL wr vs fresh wr, with CI
r, p = stats.pearsonr(t.kpl_wr, t.wr)
z = np.arctanh(r); se = 1/np.sqrt(len(t)-3)
out['corr_kpl_fresh'] = dict(r=round(float(r),4), p=round(float(p),4),
                             ci95=[round(float(np.tanh(z-1.96*se)),4), round(float(np.tanh(z+1.96*se)),4)])

# power: if TRUE transfer lift = delta, can we detect it with these n_i?
# SE of average lift assuming binomial noise per combo
pbar = t.member_mean.mean()
se_agg = float(np.sqrt(np.mean(pbar*(1-pbar)/t.n)))  # SE of lift estimate at aggregate level
se_combo = float(np.sqrt(np.mean(pbar*(1-pbar)/t.n)/len(t)))  # SE of MEAN across combos
for delta in [0.02, 0.03, 0.05, 0.08, 0.10]:
    power = 1 - stats.norm.cdf(1.96 - delta/se_combo) + stats.norm.cdf(-1.96 - delta/se_combo)
    out[f'power_delta_{delta}'] = round(float(power),4)
out['detectable_lift_80pct'] = round(float(2.8*se_combo),4)
out['se_mean_lift'] = round(float(se_combo),6)

json_dump(out, OUT + '/D3_power.json')
for k,v in out.items():
    if k!='meta': print(k, v)
