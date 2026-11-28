"""Measure role-priority structure at game level.

Is there a stable role pick order in KPL BP? E.g. jungler/mid picked first,
support last. Measure:
  1. P(role | pick stage k) — does it differ by stage?
  2. Conditional priority: given the SET of remaining missing roles, which one
     is picked? Is there a consistent ranking of roles across all states?
  3. Compare 2026-10 vs earlier windows for stability.

Uses games.parquet picks_blue/picks_red (canonical role from heroes.parquet).
"""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
h=pd.read_parquet(ROOT/"data/processed/heroes.parquet")
role=dict(zip(h.hero_id.astype(int),h.role.astype(str)))
ALL=["对抗路","中路","发育路","打野","游走"]
g=pd.read_parquet(ROOT/"data/processed/games.parquet")
g=g[(g["ban_count"]==5)&(g["date"]>="2024-10-01")].copy()

def collect(df):
    rec=[]
    for r in df.itertuples(index=False):
        for picks in ([int(x) for x in r.picks_blue],[int(x) for x in r.picks_red]):
            roles=[role.get(x,"?") for x in picks]
            seen=set()
            for k,rr in enumerate(roles):
                rec.append({"k":k+1,"role":rr,"missing_before":tuple(x for x in ALL if x not in seen)})
                seen.add(rr)
    return rec

def summary(rec,name):
    print(f"\n=== {name} (n_decisions={len(rec)}) ===")
    print("P(role | stage):")
    tab=pd.crosstab([x["k"] for x in rec],[x["role"] for x in rec],normalize="index")
    print((tab*100).round(1).to_string())
    # global role frequency
    cnt=pd.Series([x["role"] for x in rec]).value_counts(normalize=True)
    print("overall role freq:",{k:round(v,3) for k,v in cnt.items()})
    # conditional: for each missing-set size, which role picked most
    from collections import defaultdict
    bymiss=defaultdict(lambda:defaultdict(int))
    for x in rec:
        bymiss[x["missing_before"]][x["role"]]+=1
    print("top conditional picks by missing-set (size>=3, n>=20):")
    items=[]
    for ms,cc in bymiss.items():
        if len(ms)>=3 and sum(cc.values())>=20:
            top=max(cc,key=cc.get);tot=sum(cc.values())
            items.append((ms,top,cc[top]/tot,tot))
    for ms,top,frac,tot in sorted(items,key=lambda x:-x[2])[:10]:
        print(f"  missing={ms} -> pick {top} {frac:.2f} (n={tot})")
    return tab

rec_all=collect(g)
summary(rec_all,"all 2024-10+")
for lo,hi,name in [("2026-08-01","2026-09-01","2026 Aug"),("2026-10-01","2026-11-01","2026 Oct")]:
    sub=g[(g["date"]>=lo)&(g["date"]<hi)]
    summary(collect(sub),name)
