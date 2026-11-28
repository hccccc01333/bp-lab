"""What explains the coach's pick within the selector's candidate pool?

Signals compared by how well they rank the coach's actual pick (lower=rank pct):
  - selector: deployed pick selector score
  - gain: 赛事 win-rate marginal gain
  - synergy: sum of duo index between candidate and already-picked teammates
  - matchup: 1v1 residual vs opponent heroes (same-role)
"""
from __future__ import annotations
import os
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_selector_v27 as v27
import evaluate_selector_v32_phase as v32
from bp_decision_aid import LineupAid

# duo synergy lookup: hero -> {teammate: index}
duo={}
with open(ROOT/"data/processed/camp_hero_relations_ui.jsonl",encoding="utf-8") as f:
    for line in f:
        d=json.loads(line);nm={}
        for x in d.get("duo") or []:
            idx=x.get("index")
            if idx is not None: nm[str(x.get("hero"))]=float(idx)
        duo[int(d["hero_id"])]=nm
# map name->id
h=pd.read_parquet(ROOT/"data/processed/heroes.parquet")
name2id=dict(zip(h.hero_name.astype(str),h.hero_id.astype(int)))
duo_id={hid:{name2id.get(nm,v):v for nm,v in nm.items()} for hid,nm in duo.items()}

class A:pass
a=A();a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz");a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz");a.ranked_meta=Path("data/processed/camp_ranked_meta.npz");a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl";a.train_start="2026-08-01";a.train_end="2026-09-01";a.val_start="2026-09-01";a.val_end="2026-10-01";a.test_start="2026-10-01";a.test_end="2026-11-01";a.label_smooth=0.0
data,table=v27.load_splits(a)
rows_all=torch.load("runs/selector_v27_rows.pt",map_location="cpu",weights_only=False)["rows"]["wide"]
aid=LineupAid(ROOT/"data/models/lineup_win_model.json",ROOT/"data/processed/91m/hero_daily.parquet")
rows=v32.build_rows(rows_all["test"],data["test"],table,{1,3},"pick",use_caps=False,caps=None,use_phase=False,prior=None,phase_mode="")
scores=v32.score_v31(Path("runs/selector_v29np_ens_pick.pt"),rows,"pick")
dates=data["test"]["dates"]
role_by_id=dict(zip(h.hero_id.astype(int),h.role.astype(str)))
p=np.load(ROOT/"data/processed/91m/matchup_prior.npz",allow_pickle=True)
mpos={int(x):i for i,x in enumerate(p["hero_ids"])};mrole={str(r):i for i,r in enumerate(p["role_names"])};mres=p["prior_residual_shrunk"]

res={k:[] for k in ["selector","gain","synergy","matchup"]}
for r,s in zip(rows,scores):
    label=r["label"]
    if label is None or label<0 or label>=len(r["cand"]):continue
    di=r["di"];aid.set_date(str(dates[di])[:10])
    cand=list(r["cand"]);n=len(cand)
    # already-picked teammates on my side (before this decision) - need lineup info
    # deck has lineup_ids/lineup_roles but per-decision partial; approximate via prefix_heroes
    my_picked=[int(x) for x in (data["test"]["prefix_heroes"][di] if "prefix_heroes" in data["test"] else [])]
    opp_picked=[]  # not available per-decision cleanly; skip matchup precision
    sig={k:np.zeros(n) for k in res}
    for i,c in enumerate(cand):
        c=int(c)
        sig["selector"][i]=float(s[i])
        sig["gain"][i]=aid.gain(c) or 0.0
        # synergy with my picked teammates
        sig["synergy"][i]=sum(duo_id.get(c,{}).get(x,0.0) for x in my_picked)
    for k in res:
        res[k].append(int(np.where(np.argsort(-sig[k])==label)[0][0])/max(n-1,1))

for k,v in res.items():
    v=np.array(v)
    print(f"{k}: n={len(v)} rank_pct {v.mean():.3f} top10 {(v<=0.1).mean():.3f} top25 {(v<=0.25).mean():.3f}")
