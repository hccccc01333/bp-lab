# -*- coding: utf-8 -*-
"""D9 Audit 1d: is D3's '41.9% significantly below random' a misspecified null?

For a directional test with n=1,2,4 dapan games, even if the TRUE win prob is
exactly 0.5, the probability of observing wr>0.5 (or <0.5) is <50% because ties
are excluded. D3 compared 80/191 to 50% directly, and computed 'expected 50.1%'
using the 91m listed win rates as if they were the truth. This script computes
(a) the correct p=0.5 null reproduction, (b) a Monte-Carlo p-value against it,
(c) expected reproduction under winner's-curse-shrunk 91m rates.
"""
from __future__ import annotations
import os
import numpy as np
from scipy import stats
from d3_common import OUT, json_dump
import d9_consistency as C
import d9_lane_audit as A

d3map = A.CALIBERS["d3_kpl_role_hybrid"]
lmap = {int(h): frozenset([l]) for h,l in A.kb["lane_by_id"].items() if l in A.LANES}
df91 = A.df91.set_index(["subject","opp"])
rows=[]
for e in C.entries:
    s,o,ln = e["s"],e["o"],e["lane"]
    if ln not in lmap.get(s,()) or ln not in lmap.get(o,()): continue
    v = C.mu_fresh.get((s,o))
    if not v or v["n"]==0: continue
    n=v["n"]; wr=v["wr"]; d=1 if e["direction"]=="good" else -1
    rep=int((wr>0.5) if d==1 else (wr<0.5))
    p91=float(df91.loc[(s,o),"wr91"]) if (s,o) in df91.index else 0.5
    n91=int(df91.loc[(s,o),"n91"]) if (s,o) in df91.index else 200
    rows.append(dict(n=n,rep=rep,d=d,p91=p91,n91=n91))

n=np.array([r["n"] for r in rows]); rep=np.array([r["rep"] for r in rows])
d=np.array([r["d"] for r in rows]); p91=np.array([r["p91"] for r in rows])
n91=np.array([r["n91"] for r in rows])
N=len(rows); obs=int(rep.sum())

def repro_prob(p):
    q=np.where(d==1, stats.binom.sf(n//2,n,p), stats.binom.cdf((n-1)//2,n,p))
    return q

exp_true91 = float(repro_prob(p91).mean())     # D3's power calc
exp_null05 = float(repro_prob(np.full(N,0.5)).mean())
# Monte Carlo null (p=0.5)
rng=np.random.default_rng(11)
q0=repro_prob(np.full(N,0.5))
sim=(rng.random((20000,N))<q0).sum(axis=1)
p_mc=float((sim>=obs).mean())
# shrink p91 toward 0.5 by k0; find k0 where expected == observed
def exp_shrink(k0):
    ps=(n91*p91+k0*0.5)/(n91+k0)
    return float(repro_prob(ps).mean())
shrink={str(k):round(exp_shrink(k),4) for k in [0,50,100,200,400,800,1200,2000,4000]}
# k0 solving exp_shrink(k0)=obs/N via bisection
lo,hi=0.0,20000.0
for _ in range(60):
    mid=(lo+hi)/2
    if exp_shrink(mid)>obs/N: lo=mid
    else: hi=mid
k0_needed=(lo+hi)/2

res=dict(N=N,observed_reproduced=obs,observed_rate=round(obs/N,4),
         expected_if_91m_rates_true=round(exp_true91,4),
         expected_if_true_effect_zero=round(exp_null05,4),
         mc_null_p=round(p_mc,5),
         p_d3_vs_50=round(float(stats.binomtest(obs,N,0.5).pvalue),5),
         expected_under_shrink=shrink,
         k0_needed_to_match_observed=round(k0_needed,1),
         note="repro_prob(n,p)=P(wr>0.5|good) or P(wr<0.5|hard) given true p and n; "
              "ties excluded -> even small n gives <50% even at p=0.5")
json_dump(res, os.path.join(OUT,"findings","D9_null.json"))
for k,v in res.items(): print(k,v)
