"""Corrected selector role-compliance check.

Bug in earlier version: prefix_heroes includes BANS too (prefix_kind=0), so
filtering only by side mixed banned heroes into 'my picks', giving 9 heroes per
side and a bogus 50% expert-in-missing. Correct: my picks = prefix_side==side
AND prefix_kind==1 (pick).
"""
from __future__ import annotations
import os
import json,sys,numpy as np,pandas as pd,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import evaluate_selector_v27 as v27
import evaluate_selector_v32_phase as v32

h=pd.read_parquet(ROOT/"data/processed/heroes.parquet")
role=dict(zip(h.hero_id.astype(int),h.role.astype(str)))
ALL=["对抗路","中路","发育路","打野","游走"]

class A:pass
a=A();a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz");a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz");a.ranked_meta=Path("data/processed/camp_ranked_meta.npz");a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl";a.train_start="2026-08-01";a.train_end="2026-09-01";a.val_start="2026-09-01";a.val_end="2026-10-01";a.test_start="2026-10-01";a.test_end="2026-11-01";a.label_smooth=0.0
data,table=v27.load_splits(a);d=data["test"]
rows_all=torch.load("runs/selector_v27_rows.pt",map_location="cpu",weights_only=False)["rows"]["wide"]
rows=v32.build_rows(rows_all["test"],d,table,{1,3},"pick",use_caps=False,caps=None,use_phase=False,prior=None,phase_mode="")
scores=v32.score_v31(Path("runs/selector_v29np_ens_pick.pt"),rows,"pick")

def my_picks(di,side):
    ph=d["prefix_heroes"][di];ps=d["prefix_side"][di];pk=d["prefix_kind"][di]
    return [int(table.hero_ids[int(ph[j])]) for j in range(len(ph)) if int(ph[j])>=0 and int(ps[j])==side and int(pk[j])==1]

def missing_roles(di,side):
    mr=set(role.get(x,"?") for x in my_picks(di,side))
    return [x for x in ALL if x not in mr]

# 1. expert-in-missing (sanity: should match game-level ~100%)
ok=tot=0
for r in rows:
    label=r["label"]
    if label is None or label<0 or label>=len(r["cand"]):continue
    di=r["di"];side=int(d["sides"][di]);miss=missing_roles(di,side)
    eid=int(table.hero_ids[int(r["expert"])])
    tot+=1;ok+= role.get(eid,"?") in miss
print(f"expert-role-in-missing: {ok/tot:.3f} (n={tot})")

# 2. selector top-1 compliance
st={"n":0,"top1_missing":0,"top3_any":0,"top1_expert_role":0}
for r,s in zip(rows,scores):
    label=r["label"]
    if label is None or label<0 or label>=len(r["cand"]):continue
    di=r["di"];side=int(d["sides"][di]);miss=missing_roles(di,side)
    if not miss:continue
    o=np.argsort(-s)
    t1=int(table.hero_ids[int(r["cand"][o[0]])])
    t3=[int(table.hero_ids[int(r["cand"][i])]) for i in o[:3]]
    ex=int(table.hero_ids[int(r["expert"])])
    st["n"]+=1
    st["top1_missing"]+= role.get(t1,"?") in miss
    st["top3_any"]+= any(role.get(c,"?") in miss for c in t3)
    st["top1_expert_role"]+= role.get(t1,"?")==role.get(ex,"?")
n=st["n"]
print(f"selector top1 missing-role: {st['top1_missing']/n:.3f}")
print(f"selector top3 any missing-role: {st['top3_any']/n:.3f}")
print(f"selector top1 role == expert role: {st['top1_expert_role']/n:.3f}")

# 3. role-constrained filtering (correct prefix_kind now)
p=np.load(ROOT/"data/processed/91m/matchup_prior.npz",allow_pickle=True)
rname=list(p["role_names"])
hit1=hit3=base1=base3=0
for r,s in zip(rows,scores):
    label=r["label"]
    if label is None or label<0 or label>=len(r["cand"]):continue
    di=r["di"];side=int(d["sides"][di]);miss=missing_roles(di,side)
    if not miss:continue
    o=np.argsort(-s)
    rb=int(np.where(o==label)[0][0])
    s2=s.copy()
    for i,c in enumerate(r["cand"]):
        if role.get(int(table.hero_ids[int(c)]),"?") not in miss: s2[i]=-1e9
    o2=np.argsort(-s2);rf=int(np.where(o2==label)[0][0])
    base1+= rb==0;base3+= rb<3;hit1+= rf==0;hit3+= rf<3
print(f"baseline top1 {base1/n:.4f} top3 {base3/n:.4f}")
print(f"role-filtered top1 {hit1/n:.4f} top3 {hit3/n:.4f}")
Path(ROOT/"reports/selector_role_compliance.json").write_text(json.dumps({
    "expert_in_missing":ok/tot,"top1_missing":st["top1_missing"]/n,"top3_any":st["top3_any"]/n,
    "top1_expert_role":st["top1_expert_role"]/n,"base_top1":base1/n,"base_top3":base3/n,
    "filtered_top1":hit1/n,"filtered_top3":hit3/n,"n":n},ensure_ascii=False,indent=2),encoding="utf-8")
print("[out] reports/selector_role_compliance.json")
