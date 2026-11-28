"""Confirm the optimizer's-curse mechanism.

Finding: max-gain hero available at each pick does NOT predict wins (AUC 0.49),
while the coach's actual picks do (AUC 0.77). Hypothesis: the max over ~20
candidates selects inflated small-sample gains (winner's curse). Check:
  - pick_rate of max-gain candidate vs coach's actual pick
  - raw win_rate=1.0 rate among max-gain picks
  - does stronger shrinkage fix optimization? (recompute with k=0.3)
"""
from __future__ import annotations
import os
import json,sys,numpy as np,pandas as pd,torch
from pathlib import Path
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import evaluate_selector_v27 as v27
import evaluate_selector_v32_phase as v32
from calibrate_lineup_win import build_daily,date_idx,shrunk_gain

dd,hcol,WR,PR=build_daily(pd.read_parquet(ROOT/"data/processed/91m/hero_daily.parquet"),"赛事")
class A:pass
a=A();a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz");a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz");a.ranked_meta=Path("data/processed/camp_ranked_meta.npz");a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl";a.train_start="2026-08-01";a.train_end="2026-09-01";a.val_start="2026-09-01";a.val_end="2026-10-01";a.test_start="2026-10-01";a.test_end="2026-11-01";a.label_smooth=0.0
data,table=v27.load_splits(a);d=data["test"]
rows_all=torch.load("runs/selector_v27_rows.pt",map_location="cpu",weights_only=False)["rows"]["wide"]
rows=v32.build_rows(rows_all["test"],d,table,{1,3},"pick",use_caps=False,caps=None,use_phase=False,prior=None,phase_mode="")

stats={"max_pr":[],"actual_pr":[],"max_wr1":0,"actual_wr1":0,"n":0}
game_maxK={}
for K in [0.05,0.15,0.3,0.6]:game_maxK[K]={}
for r in rows:
    label=r["label"]
    if label is None or label<0 or label>=len(r["cand"]):continue
    di=r["di"];side=int(d["sides"][di]);key=(d["series_ids"][di],int(d["game_nos"][di]))
    j=date_idx(dd,str(d["dates"][di])[:10],strict=True)
    if j<0:continue
    ids=[int(table.hero_ids[int(c)]) for c in r["cand"]]
    g005=[shrunk_gain(WR[j,hcol[x]],PR[j,hcol[x]],0.05) if x in hcol else 0 for x in ids]
    bi=int(np.argmax(g005));mh=ids[bi];ah=int(table.hero_ids[int(r["expert"])])
    mpr=PR[j,hcol[mh]] if mh in hcol else np.nan;apr=PR[j,hcol[ah]] if ah in hcol else np.nan
    mwr=WR[j,hcol[mh]] if mh in hcol else np.nan
    stats["max_pr"].append(mpr);stats["actual_pr"].append(apr)
    stats["max_wr1"]+= (mwr==1.0);stats["n"]+=1
    for K in game_maxK:
        gd=game_maxK[K]
        if key not in gd:gd[key]={"mx":[0.0,0.0],"n":[0,0],"out":(float(d["outcome"][di]) if not isinstance(d["outcome"],list) else float(d["outcome"][di]))}
        gk=[shrunk_gain(WR[j,hcol[x]],PR[j,hcol[x]],K) if x in hcol else 0 for x in ids]
        gd[key]["mx"][side]+=max(gk);gd[key]["n"][side]+=1

n=stats["n"]
print(f"n={n}: max-gain candidate mean pick_rate {np.nanmean(stats['max_pr']):.4f}, coach's pick mean pick_rate {np.nanmean(stats['actual_pr']):.4f}")
print(f"max-gain candidate wr==1.0 rate {stats['max_wr1']/n:.3f}")
for K,gd in game_maxK.items():
    recs=[(v["mx"][0]/v["n"][0]-v["mx"][1]/v["n"][1],v["out"]) for v in gd.values() if v["n"][0]>0 and v["n"][1]>0]
    if not recs:continue
    x=np.array([r[0] for r in recs]);y=np.array([r[1] for r in recs])
    print(f"K={K}: max-gain lineup diff AUC {roc_auc_score(y,x):.4f} (n_games={len(recs)})")
Path(ROOT/"reports/optimizer_curse.json").write_text(json.dumps({
    "n":n,"max_pickrate":float(np.nanmean(stats['max_pr'])),"actual_pickrate":float(np.nanmean(stats['actual_pr'])),
    "max_wr1_rate":float(stats['max_wr1']/n)},ensure_ascii=False,indent=2),encoding="utf-8")
print("[out] reports/optimizer_curse.json")
