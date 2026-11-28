# -*- coding: utf-8 -*-
"""D9 Audit 3: four-way directional consistency matrix.

Sources: KPL same-lane measured matchups / 91m table / official relations /
dapan same-lane measured matchups. Compute all 6 pairwise directional agreement
rates with n, Wilson CI and p vs 50%; identify which source is the outlier.
"""
from __future__ import annotations
import os, re
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats

from d3_common import (OUT, KB, load_hero_kb, load_kpl_teams, load_fresh_labeled,
                       wilson, binom_test_two_sided, json_dump, _norm_name)

LANES = ["对抗路", "打野", "中路", "发育路", "游走"]
kb = load_hero_kb()

# 91m parse
txt = open(os.path.join(OUT, "reports", "91m_matchups.md"), encoding="utf-8").read()
entries = []
cur_s, cur_l = None, None
for line in txt.splitlines():
    m = re.match(r"### ([^（]+)（([^，]+)，", line)
    if m:
        cur_s, cur_l = _norm_name(m.group(1)), m.group(2).strip(); continue
    if not line.startswith("|") or cur_s is None: continue
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) != 6 or c[0] == "好打" or set(c[0]) <= set("- "): continue
    for side, ni, si, wi in [(0,0,1,2),(1,3,4,5)]:
        opp = _norm_name(c[ni])
        try:
            n = int(c[si]); wr = float(c[wi].strip().rstrip("%"))/100
        except ValueError:
            continue
        sid, oid = kb["id_by_name"].get(cur_s), kb["id_by_name"].get(opp)
        if sid is None or oid is None: continue
        entries.append(dict(s=sid, o=oid, lane=cur_l, direction="good" if side==0 else "hard"))

# mine with D3 lane_by_id (kpl_role hybrid)
lmap = {int(h): frozenset([l]) for h,l in kb["lane_by_id"].items() if l in LANES}
def mine(teams):
    t = teams.copy(); t["game"] = t.game_id.str.rsplit("_", n=1).str[0]
    o = defaultdict(lambda:[0,0])
    for _, grp in t.groupby("game"):
        if len(grp)!=2: continue
        pbs = {r.side:list(r.picks) for r in grp.itertuples(index=False)}
        wbs = {r.side:int(r.win) for r in grp.itertuples(index=False)}
        if set(pbs)!={"blue","red"}: continue
        lp = {}
        for sd in ("blue","red"):
            d = defaultdict(list)
            for h in pbs[sd]:
                for ln in lmap.get(h,()): d[ln].append(h)
            lp[sd] = d
        for ln in LANES:
            a,b = lp["blue"].get(ln,[]), lp["red"].get(ln,[])
            if len(a)!=1 or len(b)!=1: continue
            a,b = a[0],b[0]; wa=wbs["blue"]
            o[(a,b)][0]+=1; o[(a,b)][1]+=wa
            o[(b,a)][0]+=1; o[(b,a)][1]+=1-wa
    return {k:dict(n=v[0],wr=v[1]/v[0]) for k,v in o.items() if v[0]>0}

def dirs_from_mu(mu, min_n):
    return {k:(1 if v["wr"]>0.5 else -1 if v["wr"]<0.5 else 0)
            for k,v in mu.items() if v["n"]>=min_n}

# 91m oriented directions (dedupe conflicting)
d91 = defaultdict(set)
for e in entries:
    d91[(e["s"],e["o"])].add(1 if e["direction"]=="good" else -1)
dir91 = {k:next(iter(v)) for k,v in d91.items() if len(v)==1}
conflict91 = sum(1 for v in d91.values() if len(v)>1)

# official directions
doff = {}
for a,b in kb["counters"]:
    doff[(a,b)] = 1; doff[(b,a)] = -1

kpl = load_kpl_teams(); fresh = load_fresh_labeled()
mu_kpl = mine(kpl); mu_fresh = mine(fresh)

DIRS = {
    "KPL":    dirs_from_mu(mu_kpl, 20),
    "91m":    dir91,
    "official": doff,
    "dapan":  dirs_from_mu(mu_fresh, 10),
}

def agree(d1, d2):
    keys = set(d1) & set(d2)
    rows = [(k,d1[k],d2[k]) for k in keys if d1[k]!=0 and d2[k]!=0]
    n = len(rows)
    if not n: return dict(n=0)
    a = sum(1 for k,x,y in rows if x==y)
    rev = sum(1 for k,x,y in rows if x==-y)
    lo,hi = wilson(a,n)
    return dict(n=n, agree=a, rate=round(a/n,4), ci=[round(lo,4),round(hi,4)],
                p_vs_050=round(float(binom_test_two_sided(a,n)),6),
                reverse=rev, reverse_rate=round(rev/n,4))

pairs = [("KPL","91m"),("KPL","official"),("KPL","dapan"),
         ("91m","official"),("91m","dapan"),("official","dapan")]
primary = {f"{a}_vs_{b}": agree(DIRS[a],DIRS[b]) for a,b in pairs}

# outlier analysis: for each source, mean agreement with the other 3
outlier = {}
for s in DIRS:
    vals = []
    for t in DIRS:
        if s==t: continue
        r = agree(DIRS[s],DIRS[t])
        if r.get("n"): vals.append(r["rate"])
    outlier[s] = round(float(np.mean(vals)),4) if vals else None

# sensitivity thresholds
sens = {}
for kn, dn in [(50,20),(20,10),(30,15)]:
    D = dict(DIRS)
    D["KPL"] = dirs_from_mu(mu_kpl,kn); D["dapan"] = dirs_from_mu(mu_fresh,dn)
    sens[f"KPLn{kn}_dapanN{dn}"] = {f"{a}_vs_{b}": agree(D[a],D[b]) for a,b in pairs}

out = {"meta":{
    "task":"D9 Audit 3 four-way consistency",
    "lane_caliber":"D3 kpl_role hybrid (same as D3 reports)",
    "direction":"+1 = first hero wins >50% (or official 'counters'); 0 ties excluded",
    "primary_threshold":"KPL oriented n>=20, dapan oriented n>=10",
    "conflicting_91m_entries_dropped":conflict91,
    "source_pair_counts":{k:len(v) for k,v in DIRS.items()},
    "n_kpl_games":len(mu_kpl),"n_dapan_games":"2976 labeled",
}, "primary":primary, "outlier_mean_agreement":outlier, "sensitivity":sens}
json_dump(out, os.path.join(OUT,"findings","D9_consistency.json"))

print("source pair counts", out["meta"]["source_pair_counts"], "conflict91", conflict91)
for k,v in primary.items():
    print(f"{k:20s}", v)
print("mean agreement with other 3:", outlier)
