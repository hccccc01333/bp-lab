"""Does a lineup-quality model with interactions beat pure Σgain?

This is the crux of 'optimization vs imitation':
  - If P(win) depends only on Σ(hero gains), then win-optimal greedy pick =
    highest-gain hero = what the selector already does. Optimization adds nothing.
  - If P(win) has interactions (role coverage / synergy / counter), the best
    pick depends on the CURRENT lineup, so optimization could differ from the
    selector's imitation.

Compare test AUC (2026-10) of:
  A. Σgain only
  B. + role coverage count (own - opp)
  C. + duo synergy sum (own - opp)
  D. + matchup residual
  E. all
"""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from calibrate_lineup_win import build_daily,date_idx,shrunk_gain

daily=pd.read_parquet(ROOT/"data/processed/91m/hero_daily.parquet")
dd,hcol,WR,PR=build_daily(daily,"赛事")
g=pd.read_parquet(ROOT/"data/processed/games.parquet")
g=g[(g["ban_count"]==5)&(g["date"]>="2024-10-01")].copy()
h=pd.read_parquet(ROOT/"data/processed/heroes.parquet")
role=dict(zip(h.hero_id.astype(int),h.role.astype(str)))
ALLR=["对抗路","中路","发育路","打野","游走"]

# duo synergy lookup
duo_id={}
with open(ROOT/"data/processed/camp_hero_relations_ui.jsonl",encoding="utf-8") as f:
    name2id=dict(zip(h.hero_name.astype(str),h.hero_id.astype(int)))
    for line in f:
        d=json.loads(line)
        duo_id[int(d["hero_id"])]={name2id.get(str(x.get("hero")),-1):float(x["index"]) for x in (d.get("duo") or []) if x.get("index") is not None and str(x.get("hero")) in name2id}

p=np.load(ROOT/"data/processed/91m/matchup_prior.npz",allow_pickle=True)
mpos={int(x):i for i,x in enumerate(p["hero_ids"])};mrole={str(r):i for i,r in enumerate(p["role_names"])};mres=p["prior_residual_shrunk"]

K=0.05
rows=[]
for r in g.itertuples(index=False):
    j=date_idx(dd,str(r.date)[:10],strict=True)
    if j<0:continue
    bp=[int(x) for x in r.picks_blue];br=[int(x) for x in r.picks_red]
    # V = sum gain diff
    v=sum(shrunk_gain(WR[j,hcol[x]],PR[j,hcol[x]],K) for x in bp if x in hcol)-sum(shrunk_gain(WR[j,hcol[x]],PR[j,hcol[x]],K) for x in br if x in hcol)
    # role coverage count diff
    cov_b=len(set(role.get(x,"?") for x in bp if role.get(x,"?") in ALLR))
    cov_r=len(set(role.get(x,"?") for x in br if role.get(x,"?") in ALLR))
    rolediff=cov_b-cov_r
    # duo synergy sum diff
    def duo_sum(picks):
        s=0.0
        for i,x in enumerate(picks):
            for y in picks[i+1:]:
                s+=duo_id.get(x,{}).get(y,0.0)+duo_id.get(y,{}).get(x,0.0)
        return s
    duodiff=duo_sum(bp)-duo_sum(br)
    # matchup residual
    res=0.0
    rb_=[role.get(x,"?") for x in bp];rr_=[role.get(x,"?") for x in br]
    for rb,xb in zip(rb_,bp):
        if rb not in mrole or xb not in mpos:continue
        for rr,xr in zip(rr_,br):
            if rr==rb and xr in mpos:res+=float(mres[mrole[rb],mpos[xb],mpos[xr]])
    rows.append((v,rolediff,duodiff,res,float(r.blue_win),str(r.date)[:10]))

tr=[x for x in rows if x[5]<"2026-10-01"]
te=[x for x in rows if "2026-10-01"<=x[5]<"2026-11-01"]
print(f"train {len(tr)} test {len(te)}")
sets={
    "A:gain only":[0],
    "B:+rolecov":[0,1],
    "C:+duo":[0,2],
    "D:+matchup":[0,3],
    "E:all":[0,1,2,3],
}
report={}
for name,idx in sets.items():
    Xtr=np.array([[r[i] for i in idx] for r in tr]);ytr=np.array([r[4] for r in tr])
    Xte=np.array([[r[i] for i in idx] for r in te]);yte=np.array([r[4] for r in te])
    lr=LogisticRegression(max_iter=1000).fit(Xtr,ytr)
    pte=lr.predict_proba(Xte)[:,1]
    auc=roc_auc_score(yte,pte)
    report[name]={"auc":float(auc),"coef":lr.coef_[0].tolist()}
    print(f"{name}: AUC {auc:.4f} coef {lr.coef_[0].round(3).tolist()}")
Path(ROOT/"reports/lineup_quality_interactions.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
print("[out] reports/lineup_quality_interactions.json")
