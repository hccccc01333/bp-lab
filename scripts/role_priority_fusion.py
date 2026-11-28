"""Does train-estimated role priority COMPLEMENT the selector?

Selector's implicit role choice: 0.512 on multi-role decisions.
Historical priority (this script): 0.42.
If their errors are uncorrelated, fusing might beat 0.512.

Estimate priority P(role|missing_set) from train games (2026-08..09), apply to
test deck (2026-10): role prediction + hero top1/top3.
"""
from __future__ import annotations
import os
import json,sys,math
from collections import defaultdict
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import evaluate_selector_v27 as v27
import evaluate_selector_v32_phase as v32

h=pd.read_parquet(ROOT/"data/processed/heroes.parquet")
role_id=dict(zip(h.hero_id.astype(int),h.role.astype(str)))
ALL=["对抗路","中路","发育路","打野","游走"]
EN={"对抗路":"top","中路":"mid","发育路":"adc","打野":"jg","游走":"sup"}
g=pd.read_parquet(ROOT/"data/processed/games.parquet")
g=g[(g["ban_count"]==5)&(g["date"]>="2024-10-01")].copy()

def collect(df):
    rec=[]
    for r in df.itertuples(index=False):
        for picks in ([int(x) for x in r.picks_blue],[int(x) for x in r.picks_red]):
            seen=set()
            for k,x in enumerate(picks):
                rr=role_id.get(x,"?")
                miss=tuple(y for y in ALL if y not in seen)
                if rr in ALL and len(miss)>=2:rec.append((miss,k+1,rr))
                seen.add(rr)
    return rec

tr=collect(g[(g["date"]>="2026-08-01")&(g["date"]<"2026-10-01")])
cnt=defaultdict(lambda:defaultdict(int))
for miss,k,rr in tr:cnt[miss][rr]+=1

# stability of priority ranking between 08 and 09
tr08=collect(g[(g["date"]>="2026-08-01")&(g["date"]<"2026-09-01")])
tr09=collect(g[(g["date"]>="2026-09-01")&(g["date"]<"2026-10-01")])
def ranking(rec):
    c=defaultdict(lambda:defaultdict(int))
    for m,k,r in rec:c[m][r]+=1
    av=defaultdict(int);ch=defaultdict(int)
    for m,k,r in rec:
        for x in m:av[x]+=1
        ch[r]+=1
    return sorted(ALL,key=lambda x:-ch[x]/max(av[x],1))
print("priority 08:",[EN[x] for x in ranking(tr08)])
print("priority 09:",[EN[x] for x in ranking(tr09)])

class A:pass
a=A();a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz");a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz");a.ranked_meta=Path("data/processed/camp_ranked_meta.npz");a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl";a.train_start="2026-08-01";a.train_end="2026-09-01";a.val_start="2026-09-01";a.val_end="2026-10-01";a.test_start="2026-10-01";a.test_end="2026-11-01";a.label_smooth=0.0
data,table=v27.load_splits(a);d=data["test"]
rows_all=torch.load("runs/selector_v27_rows.pt",map_location="cpu",weights_only=False)["rows"]["wide"]
rows=v32.build_rows(rows_all["test"],d,table,{1,3},"pick",use_caps=False,caps=None,use_phase=False,prior=None,phase_mode="")
scores=v32.score_v31(Path("runs/selector_v29np_ens_pick.pt"),rows,"pick")

def my_picks(di,side):
    ph=d["prefix_heroes"][di];ps=d["prefix_side"][di];pk=d["prefix_kind"][di]
    return [int(table.hero_ids[int(ph[j])]) for j in range(len(ph)) if int(ph[j])>=0 and int(ps[j])==side and int(pk[j])==1]
def missing(di,side):
    mr=set(role_id.get(x,"?") for x in my_picks(di,side));return tuple(x for x in ALL if x not in mr)
def log_prior(miss,rr,alpha=1.0):
    miss=tuple(miss)
    dct=cnt.get(miss,{})
    tot=sum(dct.get(x,0) for x in miss)
    p=(dct.get(rr,0)+alpha)/(tot+alpha*len(miss))
    return math.log(p)

# collect test multi-role decisions
samples=[]
for r,s in zip(rows,scores):
    label=r["label"]
    if label is None or label<0 or label>=len(r["cand"]):continue
    di=r["di"];side=int(d["sides"][di]);miss=missing(di,side)
    if len(miss)<=1:continue
    ex=role_id.get(int(table.hero_ids[int(r["expert"])]),"?")
    if ex not in miss:continue
    samples.append((miss,r,s,ex,int(table.hero_ids[int(r["expert"])])))
n=len(samples);print(f"test role decisions n={n}")

# role prediction
base=0;priorhit=0
for miss,r,s,ex,eh in samples:
    o=np.argsort(-s)
    base+= role_id.get(int(table.hero_ids[int(r["cand"][o[0]])]),"?")==ex
    priorhit+= max(miss,key=lambda x:log_prior(miss,x))==ex
print(f"selector role acc {base/n:.4f} | train-priority role acc {priorhit/n:.4f}")

# fusion: add alpha*log_prior(role of candidate) to selector score
for alpha in [0.0,0.1,0.2,0.4,0.8,1.5]:
    h1=h3=0
    for miss,r,s,ex,eh in samples:
        s2=s.copy()
        for i,c in enumerate(r["cand"]):
            rr=role_id.get(int(table.hero_ids[int(c)]),"?")
            if rr in miss: s2[i]+=alpha*log_prior(miss,rr)
        o=np.argsort(-s2);rk=int(np.where(o==r["label"])[0][0])
        h1+= rk==0;h3+= rk<3
    print(f"fusion alpha={alpha}: top1 {h1/n:.4f} top3 {h3/n:.4f}")
Path(ROOT/"reports/role_priority_fusion.json").write_text(json.dumps({
    "n":n,"selector_role_acc":base/n,"priority_role_acc":priorhit/n,
    "priority_08":[EN[x] for x in ranking(tr08)],"priority_09":[EN[x] for x in ranking(tr09)]},ensure_ascii=False,indent=2),encoding="utf-8")
