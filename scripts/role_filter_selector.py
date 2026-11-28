"""Role-need as a hard filter on the selector — does it improve pick accuracy?

Coaches pick a missing-role hero ~100% of the time. If the selector sometimes
recommends a role-duplicate hero, filtering to missing-role candidates should
improve top1/top3. This is a clean, potentially positive result.
"""
from __future__ import annotations
import os
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np,pandas as pd,torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import evaluate_selector_v27 as v27
import evaluate_selector_v32_phase as v32
from series_level_ci import paired_cluster_delta

h=pd.read_parquet(ROOT/"data/processed/heroes.parquet")
role_by_id=dict(zip(h.hero_id.astype(int),h.role.astype(str)))
ALL_ROLES=["对抗路","中路","发育路","打野","游走"]

class A:pass
a=A();a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz");a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz");a.ranked_meta=Path("data/processed/camp_ranked_meta.npz");a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl";a.train_start="2026-08-01";a.train_end="2026-09-01";a.val_start="2026-09-01";a.val_end="2026-10-01";a.test_start="2026-10-01";a.test_end="2026-11-01";a.label_smooth=0.0
data,table=v27.load_splits(a)
rows_all=torch.load("runs/selector_v27_rows.pt",map_location="cpu",weights_only=False)["rows"]["wide"]
rows=v32.build_rows(rows_all["test"],data["test"],table,{1,3},"pick",use_caps=False,caps=None,use_phase=False,prior=None,phase_mode="")
scores=v32.score_v31(Path("runs/selector_v29np_ens_pick.pt"),rows,"pick")

report={}
# my picked heroes before each decision: from prefix_heroes on my side
prefix=data["test"]["prefix_heroes"]
top1_b=[];top3_b=[];top1_f=[];top3_f=[];ser=[];n_no_role=0
for r,s in zip(rows,scores):
    label=r["label"]
    if label is None or label<0 or label>=len(r["cand"]):continue
    di=r["di"]
    my_side=int(data["test"]["sides"][di])
    pside=data["test"]["prefix_side"][di]
    ph=prefix[di]
    my_picks=[int(table.hero_ids[int(ph[j])]) for j in range(len(ph)) if int(ph[j])>=0 and int(pside[j])==my_side]
    my_roles=set(role_by_id.get(x,"unknown") for x in my_picks)
    missing=[x for x in ALL_ROLES if x not in my_roles]
    if not missing:continue
    # baseline rank
    ob=np.argsort(-s);rb=int(np.where(ob==label)[0][0])
    # filtered: mask out candidates whose role not in missing
    s2=s.copy()
    for i,c in enumerate(r["cand"]):
        hid=int(table.hero_ids[int(c)])
        if role_by_id.get(hid,"unknown") not in missing: s2[i]=-1e9
    of=np.argsort(-s2);rf=int(np.where(of==label)[0][0])
    top1_b.append(rb==0);top3_b.append(rb<3);top1_f.append(rf==0);top3_f.append(rf<3)
    ser.append(str(data["test"]["series_ids"][di]))

# paired cluster delta top3
byser_b=defaultdict(list);byser_f=defaultdict(list)
for se,b,f in zip(ser,top3_b,top3_f):
    byser_b[se].append(float(b));byser_f[se].append(float(f))
common=sorted(set(byser_b)&set(byser_f))
d3=paired_cluster_delta([np.array(byser_b[x]) for x in common],[np.array(byser_f[x]) for x in common])
print(f"baseline: top1 {np.mean(top1_b):.4f} top3 {np.mean(top3_b):.4f} (n={len(top1_b)})")
print(f"role-filtered: top1 {np.mean(top1_f):.4f} top3 {np.mean(top3_f):.4f}")
print(f"delta top3 {d3['delta']*100:+.2f}pp CI [{d3['ci95'][0]*100:+.2f},{d3['ci95'][1]*100:+.2f}]")
Path(ROOT/"reports/role_filter_selector.json").write_text(json.dumps({
    "baseline_top1":float(np.mean(top1_b)),"baseline_top3":float(np.mean(top3_b)),
    "filtered_top1":float(np.mean(top1_f)),"filtered_top3":float(np.mean(top3_f)),
    "delta_top3":d3["delta"],"ci":d3["ci95"],"n":len(top1_b)},ensure_ascii=False,indent=2),encoding="utf-8")
print("[out] reports/role_filter_selector.json")
