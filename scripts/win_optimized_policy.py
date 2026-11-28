"""Clean optimization test + build the win-optimized policy.

Part 1: clean spec logit ~ actual_V + best_diff (not regret = best-actual),
        to separate 'what coach built' from 'what was available'.
Part 2: how often is selector top1 the max-gain candidate? If yes, the
        win-optimized policy IS the selector, just made explicit.
Part 3: win-optimized policy = argmax gain among role-valid candidates.
        Compare predicted win prob vs coach's actual lineup.
"""
from __future__ import annotations
import os
import json,sys,numpy as np,pandas as pd,torch
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import evaluate_selector_v27 as v27
import evaluate_selector_v32_phase as v32
from bp_decision_aid import LineupAid

h=pd.read_parquet(ROOT/"data/processed/heroes.parquet")
role=dict(zip(h.hero_id.astype(int),h.role.astype(str)))
ALLR=["对抗路","中路","发育路","打野","游走"]
aid=LineupAid(ROOT/"data/models/lineup_win_model.json",ROOT/"data/processed/91m/hero_daily.parquet")

class A:pass
a=A();a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz");a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz");a.ranked_meta=Path("data/processed/camp_ranked_meta.npz");a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl";a.train_start="2026-08-01";a.train_end="2026-09-01";a.val_start="2026-09-01";a.val_end="2026-10-01";a.test_start="2026-10-01";a.test_end="2026-11-01";a.label_smooth=0.0
data,table=v27.load_splits(a);d=data["test"]
rows_all=torch.load("runs/selector_v27_rows.pt",map_location="cpu",weights_only=False)["rows"]["wide"]
rows=v32.build_rows(rows_all["test"],d,table,{1,3},"pick",use_caps=False,caps=None,use_phase=False,prior=None,phase_mode="")
scores=v32.score_v31(Path("runs/selector_v29np_ens_pick.pt"),rows,"pick")

games={};sel_top1_is_max=0;n_dec=0;gap_sel_vs_max=0.0
for r,s in zip(rows,scores):
    label=r["label"]
    if label is None or label<0 or label>=len(r["cand"]):continue
    di=r["di"];side=int(d["sides"][di])
    key=(d["series_ids"][di],int(d["game_nos"][di]))
    if key not in games:games[key]={"best":[0.0,0.0],"actual":[0.0,0.0],"selopt":[0.0,0.0],"n":[0,0],"outcome":(float(d["outcome"][di]) if not isinstance(d["outcome"],list) else float(d["outcome"][di]))}
    aid.set_date(str(d["dates"][di])[:10])
    cands=[int(table.hero_ids[int(c)]) for c in r["cand"]]
    gains=[aid.gain(c) or 0.0 for c in cands]
    best=max(gains);bi=int(np.argmax(gains))
    actual=aid.gain(int(table.hero_ids[int(r["expert"])])) or 0.0
    sel_top=int(np.argmax(s));sel_gain=gains[sel_top]
    n_dec+=1
    sel_top1_is_max+= (sel_top==bi)
    gap_sel_vs_max+= (best-sel_gain)
    games[key]["best"][side]+=best
    games[key]["actual"][side]+=actual
    games[key]["selopt"][side]+=sel_gain
    games[key]["n"][side]+=1
print(f"decisions n={n_dec}: selector top1 == max-gain {sel_top1_is_max/n_dec:.3f}; avg gap sel-to-max {gap_sel_vs_max/n_dec:.4f}")

recs=[]
for key,g in games.items():
    if g["n"][0]==0 or g["n"][1]==0:continue
    b0,b1=g["best"][0]/g["n"][0],g["best"][1]/g["n"][1]
    a0,a1=g["actual"][0]/g["n"][0],g["actual"][1]/g["n"][1]
    s0,s1=g["selopt"][0]/g["n"][0],g["selopt"][1]/g["n"][1]
    recs.append({"actual_V":a0-a1,"best_diff":b0-b1,"sel_V":s0-s1,"yb":g["outcome"],"sid":key[0]})
df=pd.DataFrame(recs);n=len(df)
print(f"games n={n}")

# Part 1: clean spec
for feats in [["actual_V"],["best_diff"],["actual_V","best_diff"],["actual_V","sel_V"]]:
    lr=LogisticRegression(max_iter=1000).fit(df[feats],df.yb)
    auc=roc_auc_score(df.yb,lr.predict_proba(df[feats])[:,1])
    print(f"spec {feats}: coef {lr.coef_[0].round(3).tolist()} AUC {auc:.4f}")

# Part 3: predicted win prob of coach vs selector-optimal lineups
a2=LineupAid(ROOT/"data/models/lineup_win_model.json",ROOT/"data/processed/91m/hero_daily.parquet")
model=json.load(open(ROOT/"data/models/lineup_win_model.json",encoding="utf-8"));aa=model["intercept"];bb=model["coef"]
import math
def pw(v):return 1/(1+math.exp(-(aa+bb*v)))
print(f"mean predicted P(win): coach actual {pw(df.actual_V.mean()):.4f}, selector-opt {pw(df.sel_V.mean()):.4f}, best-available {pw(df.best_diff.mean()):.4f}")
# which correlates with outcome better?
for f in ["actual_V","sel_V","best_diff"]:
    auc=roc_auc_score(df.yb,df[f]);print(f"{f} AUC {auc:.4f}")

Path(ROOT/"reports/win_optimized_policy.json").write_text(json.dumps({
    "n_decisions":n_dec,"sel_top1_is_maxfrac":float(sel_top1_is_max/n_dec),
    "n_games":n,
    "pred_pwin_coach":float(pw(df.actual_V.mean())),"pred_pwin_selector":float(pw(df.sel_V.mean())),
    "pred_pwin_best":float(pw(df.best_diff.mean()))},ensure_ascii=False,indent=2),encoding="utf-8")
print("[out] reports/win_optimized_policy.json")
