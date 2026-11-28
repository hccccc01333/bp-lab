"""Construct a longer-window 赛事 win rate (pick_rate-weighted) and retest the
optimizer's curse: does argmax on a smoothed signal predict wins?

wr_smooth[day,hero] = Σ_{d<day, window} wr*pr / Σ pr, then shrink.
Test max-gain lineup diff AUC vs real outcomes for W=1,3,7,14,30.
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
from calibrate_lineup_win import build_daily,date_idx

dd,hcol,WR,PR=build_daily(pd.read_parquet(ROOT/"data/processed/91m/hero_daily.parquet"),"赛事")
WR=np.nan_to_num(WR,nan=0.0);PR=np.nan_to_num(PR,nan=0.0)
nh=WR.shape[1]
class A:pass
a=A();a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz");a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz");a.ranked_meta=Path("data/processed/camp_ranked_meta.npz");a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl";a.train_start="2026-08-01";a.train_end="2026-09-01";a.val_start="2026-09-01";a.val_end="2026-10-01";a.test_start="2026-10-01";a.test_end="2026-11-01";a.label_smooth=0.0
data,table=v27.load_splits(a);d=data["test"]
rows_all=torch.load("runs/selector_v27_rows.pt",map_location="cpu",weights_only=False)["rows"]["wide"]
rows=v32.build_rows(rows_all["test"],d,table,{1,3},"pick",use_caps=False,caps=None,use_phase=False,prior=None,phase_mode="")

def smooth_gain(W,k=0.05):
    out=np.zeros((len(dd),nh),dtype=np.float64)
    cnum=np.zeros(nh);cden=np.zeros(nh)
    for j in range(len(dd)):
        if j>0:
            cnum+=WR[j-1]*PR[j-1];cden+=PR[j-1]
        if j-W>0:
            cnum-=WR[j-W]*PR[j-W];cden-=PR[j-W]
        out[j]=(cnum+k*0.5)/(cden+k)-0.5
    return out

report={}
for W in [1,3,7,14,30]:
    sg=smooth_gain(W)
    games={};nd=0;actual_gains=[];best_gains=[]
    for r in rows:
        label=r["label"]
        if label is None or label<0 or label>=len(r["cand"]):continue
        di=r["di"];side=int(d["sides"][di]);key=(d["series_ids"][di],int(d["game_nos"][di]))
        j=date_idx(dd,str(d["dates"][di])[:10],strict=True)
        if j<0:continue
        ids=[int(table.hero_ids[int(c)]) for c in r["cand"]]
        g=np.array([sg[j,hcol[x]] if x in hcol else 0.0 for x in ids])
        best=g.max();actual=sg[j,hcol[int(table.hero_ids[int(r["expert"])])]] if int(table.hero_ids[int(r["expert"])]) in hcol else 0.0
        nd+=1;actual_gains.append(actual);best_gains.append(best)
        if key not in games:games[key]={"mx":[0.,0.],"n":[0,0],"out":(float(d["outcome"][di]) if not isinstance(d["outcome"],list) else float(d["outcome"][di]))}
        games[key]["mx"][side]+=best;games[key]["n"][side]+=1
    recs=[(v["mx"][0]/v["n"][0]-v["mx"][1]/v["n"][1],v["out"]) for v in games.values() if v["n"][0]>0 and v["n"][1]>0]
    x=np.array([r[0] for r in recs]);y=np.array([r[1] for r in recs])
    auc=roc_auc_score(y,x)
    # does coach's actual smoothed gain predict wins (control)?
    g2={}
    for r in rows:
        label=r["label"]
        if label is None or label<0 or label>=len(r["cand"]):continue
        di=r["di"];side=int(d["sides"][di]);key=(d["series_ids"][di],int(d["game_nos"][di]))
        j=date_idx(dd,str(d["dates"][di])[:10],strict=True)
        if j<0:continue
        actual=sg[j,hcol[int(table.hero_ids[int(r["expert"])])]] if int(table.hero_ids[int(r["expert"])]) in hcol else 0.0
        if key not in g2:g2[key]={"act":[0.,0.],"n":[0,0],"out":(float(d["outcome"][di]) if not isinstance(d["outcome"],list) else float(d["outcome"][di]))}
        g2[key]["act"][side]+=actual;g2[key]["n"][side]+=1
    r2=[(v["act"][0]/v["n"][0]-v["act"][1]/v["n"][1],v["out"]) for v in g2.values() if v["n"][0]>0 and v["n"][1]>0]
    auc_actual=roc_auc_score([a[1] for a in r2],[a[0] for a in r2])
    report[f"W{W}"]={"maxgain_auc":float(auc),"coach_gain_auc":float(auc_actual),"n_games":len(recs)}
    print(f"W={W}: max-gain AUC {auc:.4f} | coach-actual-gain AUC {auc_actual:.4f} (n={len(recs)})")
Path(ROOT/"reports/long_window_91m.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
print("[out] reports/long_window_91m.json")
