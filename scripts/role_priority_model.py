"""Train→test role-priority model at game level (no deck index issues).

Model: P(chosen_role | missing_set, stage) estimated from train games with
Laplace smoothing..Test on 2026-10. Compare:
  - uniform baseline (1/|missing|)
  - selector top1 role (from deck, ~0.512 on multi-role decisions)
  - empirical priority model

Also test whether the priority is STABLE (train 2026-08 vs 2026-09) and whether
a single global role ranking exists.
"""
from __future__ import annotations
import json,sys
from collections import defaultdict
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
            seen=set()
            for k,x in enumerate(picks):
                rr=role.get(x,"?")
                miss=tuple(y for y in ALL if y not in seen)
                if rr in ALL and len(miss)>=2:
                    rec.append((miss,k+1,rr))
                seen.add(rr)
    return rec

def fit(rec):
    # count[missing][role] with stage split optional
    cnt=defaultdict(lambda:defaultdict(int))
    cnt_stage=defaultdict(lambda:defaultdict(int))
    for miss,k,rr in rec:
        cnt[miss][rr]+=1
        cnt_stage[(miss,min(k,5))][rr]+=1
    return cnt,cnt_stage

def predict(cnt,cnt_stage,miss,k,alpha=1.0,use_stage=False):
    d=cnt_stage.get((miss,min(k,5)),{}) if use_stage else cnt.get(miss,{})
    scores={rr:d.get(rr,0)+alpha for rr in miss}
    return max(scores,key=scores.get),scores

# windows
tr=collect(g[(g["date"]>="2026-08-01")&(g["date"]<"2026-10-01")])
te=collect(g[(g["date"]>="2026-10-01")&(g["date"]<"2026-11-01")])
cnt,cnt_stage=fit(tr)
print(f"train decisions {len(tr)}, test decisions {len(te)}")

for use_stage in [False,True]:
    for alpha in [0.5,1.0,2.0,4.0]:
        hit=0;uni=0
        for miss,k,rr in te:
            pred,_=predict(cnt,cnt_stage,miss,k,alpha,use_stage)
            hit+= pred==rr
            uni+= 1.0/len(miss)
        print(f"stage={use_stage} alpha={alpha}: priority acc {hit/len(te):.4f} | uniform {uni/len(te):.4f} (n={len(te)})")

# stability: train 08 vs train 09, both evaluated on 10
tr08=collect(g[(g["date"]>="2026-08-01")&(g["date"]<"2026-09-01")])
tr09=collect(g[(g["date"]>="2026-09-01")&(g["date"]<"2026-10-01")])
c8,s8=fit(tr08);c9,s9=fit(tr09)
for name,c,cs in [("08",c8,s8),("09",c9,s9)]:
    hit=sum(predict(c,cs,m,k,1.0,False)[0]==rr for m,k,rr in te)
    print(f"train {name} -> test10: {hit/len(te):.4f}")

# global role ranking: for each role, average P(picked | available)
avail=defaultdict(int);chosen=defaultdict(int)
for miss,k,rr in tr:
    for x in miss:avail[x]+=1
    chosen[rr]+=1
rank=sorted(ALL,key=lambda x:-chosen[x]/max(avail[x],1))
print("global priority (P picked|available):",[(x,round(chosen[x]/max(avail[x],1),3)) for x in rank])
Path(ROOT/"reports/role_priority_model.json").write_text(json.dumps({
    "test_n":len(te),"train_n":len(tr),
    "global_priority":[(x,chosen[x]/max(avail[x],1)) for x in rank]
},ensure_ascii=False,indent=2),encoding="utf-8")
