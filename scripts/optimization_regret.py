"""Optimization objective: does the coach's suboptimal pick COST wins?

Reframe from imitation to optimization:
  - P(win) is additive in hero gain (AUC 0.80, interactions add nothing)
  - So win-optimal pick at each decision = max-gain candidate
  - regret = (best gain in candidate pool) - (coach's actual pick gain)

Question: controlling for the actual lineup strength (actual_V, which already
predicts wins at AUC 0.80), does the coach's regret predict LOSSES?
  - If yes: the coach leaves wins on the table -> an optimization tool has value
  - If no: the suboptimal pick has no extra cost (actual gain already captures it)
    -> optimization adds nothing beyond what selector already does

Uses selector candidate pools (cand) for realistic 'available heroes'.
"""
from __future__ import annotations
import os
import json,sys,numpy as np,pandas as pd,torch
from pathlib import Path
from sklearn.linear_model import LogisticRegression
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import evaluate_selector_v27 as v27
import evaluate_selector_v32_phase as v32
from bp_decision_aid import LineupAid

h=pd.read_parquet(ROOT/"data/processed/heroes.parquet")
role=dict(zip(h.hero_id.astype(int),h.role.astype(str)))
aid=LineupAid(ROOT/"data/models/lineup_win_model.json",ROOT/"data/processed/91m/hero_daily.parquet")

class A:pass
a=A();a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz");a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz");a.ranked_meta=Path("data/processed/camp_ranked_meta.npz");a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl";a.train_start="2026-08-01";a.train_end="2026-09-01";a.val_start="2026-09-01";a.val_end="2026-10-01";a.test_start="2026-10-01";a.test_end="2026-11-01";a.label_smooth=0.0
data,table=v27.load_splits(a);d=data["test"]
rows_all=torch.load("runs/selector_v27_rows.pt",map_location="cpu",weights_only=False)["rows"]["wide"]
rows=v32.build_rows(rows_all["test"],d,table,{1,3},"pick",use_caps=False,caps=None,use_phase=False,prior=None,phase_mode="")
scores=v32.score_v31(Path("runs/selector_v29np_ens_pick.pt"),rows,"pick")

# per-game aggregates keyed by series+game_no
games={}
for r,s in zip(rows,scores):
    label=r["label"]
    if label is None or label<0 or label>=len(r["cand"]):continue
    di=r["di"];side=int(d["sides"][di])
    key=(d["series_ids"][di],int(d["game_nos"][di]))
    if key not in games:games[key]={"regret":[0.0,0.0],"actual":[0.0,0.0],"n":[0,0],"outcome":float(d["outcome"][di]) if not isinstance(d["outcome"],list) else float(d["outcome"][di])}
    aid.set_date(str(d["dates"][di])[:10])
    cand_gains=[aid.gain(int(table.hero_ids[int(c)])) or 0.0 for c in r["cand"]]
    best=max(cand_gains)
    actual_g=aid.gain(int(table.hero_ids[int(r["expert"])])) or 0.0
    games[key]["regret"][side]+= (best-actual_g)
    games[key]["actual"][side]+= actual_g
    games[key]["n"][side]+=1

recs=[]
for key,g in games.items():
    if g["n"][0]==0 or g["n"][1]==0:continue
    # normalize per pick count (usually 5 each)
    rb=g["regret"][0]/g["n"][0];rr=g["regret"][1]/g["n"][1]
    ab=g["actual"][0]/g["n"][0];ar=g["actual"][1]/g["n"][1]
    recs.append({"regret_diff":rb-rr,"actual_V":ab-ar,"yb":g["outcome"],"sid":key[0]})
df=pd.DataFrame(recs)
print(f"games n={len(df)}, regret_diff mean {df.regret_diff.mean():.3f} std {df.regret_diff.std():.3f}")
print(f"actual_V mean {df.actual_V.mean():.3f}, blue_win {df.yb.mean():.3f}")

# 1. does regret predict losses unconditionally?
lr=LogisticRegression(max_iter=1000).fit(df[["regret_diff"]],df.yb)
print(f"regret only: coef {lr.coef_[0][0]:.3f} (negative=more regret -> more losses)")

# 2. controlling for actual_V
X=df[["actual_V","regret_diff"]]
lr2=LogisticRegression(max_iter=1000).fit(X,df.yb)
print(f"control actual_V: actual_V coef {lr2.coef_[0][0]:.3f}, regret coef {lr2.coef_[0][1]:.3f}")
# significance via bootstrap on regret coefficient (cluster by series)
from sklearn.metrics import roc_auc_score
def auc_of(pred,y):return roc_auc_score(y,pred)
# bootstrap coef
rng=np.random.default_rng(0);coefs=[]
sids=df.sid.values
for b in range(400):
    pick=rng.choice(len(df),len(df),replace=True)
    try:
        l=LogisticRegression(max_iter=1000).fit(df.iloc[pick][["actual_V","regret_diff"]],df.iloc[pick].yb)
        coefs.append(l.coef_[0][1])
    except:pass
coefs=np.array(coefs)
print(f"regret coef bootstrap mean {coefs.mean():.3f} 95%CI [{np.percentile(coefs,2.5):.3f},{np.percentile(coefs,97.5):.3f}]")

# 3. AUC comparison: actual_V vs actual_V+regret
p1=LogisticRegression(max_iter=1000).fit(df[["actual_V"]],df.yb).predict_proba(df[["actual_V"]])[:,1]
p2=lr2.predict_proba(X)[:,1]
print(f"AUC actual_V {auc_of(p1,df.yb):.4f} -> +regret {auc_of(p2,df.yb):.4f}")

Path(ROOT/"reports/optimization_regret.json").write_text(json.dumps({
    "n":len(df),"regret_coef_controlled":float(lr2.coef_[0][1]),
    "regret_ci":[float(np.percentile(coefs,2.5)),float(np.percentile(coefs,97.5))],
    "auc_actualV":float(auc_of(p1,df.yb)),"auc_plus_regret":float(auc_of(p2,df.yb))},ensure_ascii=False,indent=2),encoding="utf-8")
print("[out] reports/optimization_regret.json")
