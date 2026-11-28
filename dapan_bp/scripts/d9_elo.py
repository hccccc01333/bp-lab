# -*- coding: utf-8 -*-
"""D9 Audit 4: Elo confound in D3's 'KPL combo lift slightly stronger' result.

D3: KPL top25 shrunk wr 0.604 vs dapan 0.589; lift 0.153 vs 0.124 (both p<0.01).
Hypothesis: KPL combos are played by stronger teams -> high win rate is team
strength, not combo synergy. Fit P(win|elo_diff) on KPL games, then recompute
combo win rate / lift as Elo-residual ('Elo-adjusted'). Check whether the
KPL-vs-dapan lift gap disappears.
"""
from __future__ import annotations
import itertools, os
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from d3_common import (OUT, load_kpl_teams, load_fresh_labeled, hero_marginals,
                       beta_shrink, wilson, json_dump, nm, load_hero_kb)

KB_HERO = load_hero_kb()
G = pd.read_parquet(os.path.join(OUT, "data", "processed", "games.parquet"))
games = G.copy()
kpl = load_kpl_teams()
kpl_rec = kpl[kpl.year >= 2025].copy()
fresh = load_fresh_labeled()

# ---- 1. fit P(win | elo_diff) ----
Xg = games[["elo_diff_blue"]].dropna()
yg = games.loc[Xg.index, "blue_win"].astype(int)
clf = LogisticRegression(max_iter=1000).fit(Xg, yg)
a0, b1 = float(clf.intercept_[0]), float(clf.coef_[0][0])
auc_games = roc_auc_score(yg, clf.predict_proba(Xg)[:,1])
# per team-game predicted p from signed elo_diff
def p_elo(ed): return expit(a0 + b1*np.asarray(ed, dtype=float))
p_all = p_elo(kpl.elo_diff.values)
auc_team = roc_auc_score(kpl.win.values, p_all)
fit_info = dict(intercept=a0, coef=b1, auc_games=round(auc_games,4),
                auc_team=round(auc_team,4), mean_p=round(float(p_all.mean()),4),
                elo_diff_recent_mean=round(float(kpl_rec.elo_diff.mean()),3),
                n_games=len(Xg))

# ---- 2. aggregate combos with Elo residuals ----
def combo_elo_table(teams):
    marg_n = defaultdict(lambda: [0,0,0.0])  # hero -> [n,wins,sum_p]
    cb_n = defaultdict(lambda: [0,0,0.0])    # (2,ids) -> [n,wins,sum_p]
    for r in teams.itertuples(index=False):
        p = float(expit(a0 + b1*r.elo_diff))
        hs = sorted(set(int(h) for h in r.picks))
        for h in hs:
            marg_n[h][0]+=1; marg_n[h][1]+=int(r.win); marg_n[h][2]+=p
        for c in itertools.combinations(hs, 2):
            v = cb_n[(2,c)]; v[0]+=1; v[1]+=int(r.win); v[2]+=p
    base = float(teams.win.mean())
    hero = {h: dict(n=v[0], wr=v[1]/v[0], ep=v[2]/v[0], resid=v[1]/v[0]-v[2]/v[0])
            for h,v in marg_n.items() if v[0]>=10}
    rows=[]
    for (sz,ids), v in cb_n.items():
        if v[0] < 30: continue
        n, w, sp = v
        wr = w/n; ep = sp/n
        mw = np.mean([hero[h]["wr"] for h in ids])
        mep = np.mean([hero[h]["ep"] for h in ids])
        raw_lift = wr - mw
        # adjusted: center residual at base (approx 0.5)
        adj_wr = wr - (ep - base)
        adj_mw = mw - (mep - base)
        adj_lift = adj_wr - adj_mw
        rows.append(dict(ids=list(ids), label="+".join(nm(i,KB_HERO) for i in ids),
                         n=n, wins=w, wr=round(wr,4), shrunk=round(beta_shrink(w,n),4),
                         exp_wr=round(ep,4), elo_adv=round(ep-base,4),
                         raw_lift=round(raw_lift,4),
                         adj_wr=round(adj_wr,4), adj_shrunk=round(beta_shrink(w,n)-(ep-base),4),
                         adj_lift=round(adj_lift,4),
                         member_ep=round(mep,4)))
    return pd.DataFrame(rows), base

kpl_tab, base_kpl = combo_elo_table(kpl_rec)
# dapan combos (no Elo) for comparison - replicate D3 fresh library lift
def dapan_tab(teams):
    md = defaultdict(lambda:[0,0])
    cb = defaultdict(lambda:[0,0])
    for r in teams.itertuples(index=False):
        hs = sorted(set(int(h) for h in r.picks))
        for h in hs: md[h][0]+=1; md[h][1]+=int(r.win)
        for c in itertools.combinations(hs,2):
            v=cb[c]; v[0]+=1; v[1]+=int(r.win)
    hero={h:v[1]/v[0] for h,v in md.items() if v[0]>=10}
    rows=[]
    base=float(teams.win.mean())
    for ids,v in cb.items():
        if v[0]<40: continue
        n,w=v; wr=w/n; mw=np.mean([hero[h] for h in ids])
        rows.append(dict(ids=list(ids),n=n,wr=wr,shrunk=beta_shrink(w,n),lift=wr-mw))
    return pd.DataFrame(rows)
dp = dapan_tab(fresh)

# ---- 3. D3-style top25 comparisons ----
kpl_top_wr = kpl_tab.nlargest(25,"shrunk")
kpl_top_lift = kpl_tab.nlargest(25,"raw_lift")
dp_top_wr = dp.nlargest(25,"shrunk")
dp_top_lift = dp.nlargest(25,"lift")

def mwu(a,b):
    return float(stats.mannwhitneyu(a,b,alternative="two-sided").pvalue)

summary = dict(
    fit=fit_info,
    kpl_n_pairs=len(kpl_tab), dapan_n_pairs=len(dp),
    top25_by_shrunk=dict(
        kpl_raw_wr=round(float(kpl_top_wr.wr.mean()),4),
        kpl_adj_wr=round(float(kpl_top_wr.adj_wr.mean()),4),
        kpl_raw_shrunk=round(float(kpl_top_wr.shrunk.mean()),4),
        kpl_adj_shrunk=round(float(kpl_top_wr.adj_shrunk.mean()),4),
        dapan_wr=round(float(dp_top_wr.wr.mean()),4),
        dapan_shrunk=round(float(dp_top_wr.shrunk.mean()),4),
        kpl_mean_elo_adv=round(float(kpl_top_wr.elo_adv.mean()),4)),
    top25_by_lift=dict(
        kpl_raw_lift=round(float(kpl_top_lift.raw_lift.mean()),4),
        kpl_adj_lift=round(float(kpl_top_lift.adj_lift.mean()),4),
        dapan_lift=round(float(dp_top_lift.lift.mean()),4),
        dapan_lift_d3_selection=round(float(dp_top_wr.lift.mean()),4),
        dapan_lift_d3_selection_p_raw=mwu(kpl_top_lift.raw_lift, dp_top_wr.lift),
        dapan_lift_d3_selection_p_adj=mwu(kpl_top_lift.adj_lift, dp_top_wr.lift),
        kpl_mean_elo_adv=round(float(kpl_top_lift.elo_adv.mean()),4),
        dapan_lift_compare_p_raw=mwu(kpl_top_lift.raw_lift, dp_top_lift.lift),
        dapan_lift_compare_p_adj=mwu(kpl_top_lift.adj_lift, dp_top_lift.lift)),
)
# Are top combos played by stronger teams than all combos?
summary["elo_adv_all_pairs_mean"] = round(float(kpl_tab.elo_adv.mean()),4)
summary["elo_adv_top_lift_mean"] = round(float(kpl_top_lift.elo_adv.mean()),4)
summary["top_lift_adj_shrink_vs_raw_pp"] = round(float(kpl_top_lift.adj_lift.mean()-kpl_top_lift.raw_lift.mean()),4)

# bootstrap CI of the KPL-vs-dapan lift gap (raw vs adjusted), cluster not needed (pair-level)
rng=np.random.default_rng(7)
def boot_gap(a,b,n=2000):
    aa=rng.choice(a,size=(n,len(a)),replace=True).mean(axis=1)
    bb=rng.choice(b,size=(n,len(b)),replace=True).mean(axis=1)
    d=aa-bb
    return [round(float(np.percentile(d,2.5)),4),round(float(np.percentile(d,97.5)),4)]
summary["gap_raw_ci"]=boot_gap(kpl_top_lift.raw_lift.values, dp_top_lift.lift.values)
summary["gap_adj_ci"]=boot_gap(kpl_top_lift.adj_lift.values, dp_top_lift.lift.values)

json_dump(dict(meta=dict(task="D9 Audit4 Elo confound", fit=fit_info,
                         note="KPL combos n>=30 (2025-26); dapan n>=40, true labels; "
                              "Elo residual = wr - (Pwin_elo - base); adj_lift = raw_lift - (combo Elo adv - member Elo adv)"),
               summary=summary,
               top_lift_rows=kpl_top_lift.head(25).to_dict("records")),
          os.path.join(OUT,"findings","D9_elo.json"))

print("fit", fit_info)
print("kpl pairs",len(kpl_tab),"dapan pairs",len(dp))
for k,v in summary.items():
    if k not in ("fit",): print(k, v)
