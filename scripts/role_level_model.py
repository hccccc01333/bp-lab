"""Can a role-level aggregate beat the selector's implicit role choice?

Selector top1 is always a missing-role hero, but matches the coach's role only
61.4% of the time when multiple roles are missing. Test:
  - baseline: selector top1's role (0.614)
  - role-aggregate: for each missing role, sum/max the selector's scores of its
    candidate heroes; predict the role with highest aggregate
  - role + gain, role + role-order prior

If none beat 0.614, role-level modeling adds nothing -- the selector already
makes the best role decision it can.
"""
from __future__ import annotations
import os
import json,sys,numpy as np,pandas as pd,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import evaluate_selector_v27 as v27
import evaluate_selector_v32_phase as v32
from bp_decision_aid import LineupAid

h=pd.read_parquet(ROOT/"data/processed/heroes.parquet")
role=dict(zip(h.hero_id.astype(int),h.role.astype(str)))
ALL=["对抗路","中路","发育路","打野","游走"]
aid=LineupAid(ROOT/"data/models/lineup_win_model.json",ROOT/"data/processed/91m/hero_daily.parquet")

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
    mr=set(role.get(x,"?") for x in my_picks(di,side));return [x for x in ALL if x not in mr]

# collect role decision samples
samples=[]
for r,s in zip(rows,scores):
    label=r["label"]
    if label is None or label<0 or label>=len(r["cand"]):continue
    di=r["di"];side=int(d["sides"][di]);miss=missing(di,side)
    if len(miss)<=1:continue
    ex_role=role.get(int(table.hero_ids[int(r["expert"])]),"?")
    if ex_role not in miss:continue
    aid.set_date(str(d["dates"][di])[:10])
    cands=[(int(table.hero_ids[int(c)]),float(sv),aid.gain(int(table.hero_ids[int(c)])) or 0.0) for c,sv in zip(r["cand"],s)]
    samples.append((miss,ex_role,cands,r,s))
print(f"role-decision samples: {len(samples)}")

def acc(pred):
    return sum(p==ex for _,_,_,_,ex,_ in [(m,e,c,rr,ss,None) for m,e,c,rr,ss in []] ) # placeholder

# baseline: selector top1 role
base=0;n=0
for miss,ex,cands,r,s in samples:
    o=np.argsort(-s);t1=cands[o[0]][0]
    base+= role.get(t1,"?")==ex;n+=1
print(f"baseline (selector top1 role): {base/n:.4f}")

# role aggregate strategies
for agg in ["sum","max","mean"]:
    for use_gain in [False,True]:
        hit=0
        for miss,ex,cands,r,s in samples:
            scores_by_role={rr:[] for rr in miss}
            for hid,sv,gv in cands:
                rr=role.get(hid,"?")
                if rr in scores_by_role:
                    scores_by_role[rr].append(sv+(gv if use_gain else 0))
            pred=None;best=-1e18
            for rr in miss:
                vals=scores_by_role[rr]
                if not vals:continue
                v={"sum":sum(vals),"max":max(vals),"mean":np.mean(vals)}[agg]
                if v>best:best=v;pred=rr
            hit+= pred==ex
        print(f"role-agg {agg} gain={use_gain}: {hit/n:.4f}")
Path(ROOT/"reports/role_level_model.json").write_text(json.dumps({"baseline":base/n,"n":n},ensure_ascii=False,indent=2),encoding="utf-8")
