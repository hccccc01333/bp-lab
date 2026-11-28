# -*- coding: utf-8 -*-
"""D9 Audit 1c/3b: stratify 91m reproduction & 91m-vs-dapan agreement by dapan n.
Reconciles 41.9% overall reproduction with 60.8% agreement at dapan n>=10.
"""
from __future__ import annotations
import os
import numpy as np
from scipy import stats
from d3_common import OUT, wilson, binom_test_two_sided, json_dump
import d9_consistency as C
import d9_lane_audit as A

# Build oriented 91m direction & dapan wr (D3 lane caliber, all n)
d91 = C.dir91
mu_fresh = C.mu_fresh

def bucket(n):
    if n <= 2: return "n1_2"
    if n <= 5: return "n3_5"
    if n <= 9: return "n6_9"
    if n <= 19: return "n10_19"
    return "n20plus"

rows = []
for (s,o), d in d91.items():
    v = mu_fresh.get((s,o))
    if not v: continue
    n = v["n"]
    wr = v["wr"]
    rep = int((wr>0.5) if d==1 else (wr<0.5))
    rows.append(dict(s=s,o=o,n=n,wr=wr,d=d,rep=rep,bucket=bucket(n)))

import pandas as pd
df = pd.DataFrame(rows)
out = {"meta":{"note":"oriented 91m pairs with any dapan same-lane matchup (D3 lane caliber)"},
       "strata":{}}
for b, g in df.groupby("bucket"):
    a = int(g.rep.sum()); n = len(g)
    lo,hi = wilson(a,n)
    exp = []
    for _,r in g.iterrows():
        nn,pp = int(r.n), float(A.df91.set_index(["subject","opp"]).wr91.get((r.s,r.o), 0.5))
        # 91m wr91 is the SUBJECT's win rate in BOTH directions (good>0.5, hard<0.5)
        p = pp
        if r.d==1: exp.append(float(stats.binom.sf(nn//2,nn,p)))
        else: exp.append(float(stats.binom.cdf((nn-1)//2,nn,p)))
    out["strata"][b] = dict(n=n, agree=a, rate=round(a/n,4),
                            ci=[round(lo,4),round(hi,4)],
                            p=round(float(binom_test_two_sided(a,n)),5),
                            expected_if_true=round(float(np.mean(exp)),4),
                            median_n=float(g.n.median()))
json_dump(out, os.path.join(OUT,"findings","D9_nstrat.json"))
for b,d in out["strata"].items():
    print(f"{b:8s} n={d['n']:4d} rate={d['rate']:.4f} CI={d['ci']} p={d['p']} exp={d['expected_if_true']} medn={d['median_n']}")
