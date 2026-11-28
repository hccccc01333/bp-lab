"""
D1 final: bootstrap CI for player-skill AUC, KPL-side baseline reproduction,
and consolidated findings ledger D1_summary.json.
"""
import os, json
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
import d1_common as C

ROOT=C.ROOT
OUT_J=os.path.join(ROOT,"dapan_bp","findings","D1_summary.json")
SPLIT="2026-11-01"

def boot_auc(y,pr,n=2000,seed=7):
    rng=np.random.default_rng(seed); y=np.asarray(y); pr=np.asarray(pr); out=[]
    for _ in range(n):
        idx=rng.integers(0,len(y),len(y))
        if len(np.unique(y[idx]))<2: continue
        out.append(roc_auc_score(y[idx],pr[idx]))
    return float(np.percentile(out,2.5)),float(np.percentile(out,97.5))

def main():
    summary={}
    games=C.load_peak_games().sort_values("datetime").reset_index(drop=True)
    pr=C.load_priors("new")["peak_win"]
    tr=games[games.date<SPLIT].reset_index(drop=True)
    te=games[games.date>=SPLIT].reset_index(drop=True)

    # ---- skill advantage CI ----
    def skill(df):
        ms=pd.to_numeric(df.master_score,errors="coerce").values
        ac=pd.to_numeric(df.acnt_camp,errors="coerce").values
        return np.nan_to_num(np.where(ac==1,ms,-ms),nan=0.0)
    atr,ate=skill(tr),skill(te)
    m=LogisticRegression(solver="lbfgs",max_iter=2000).fit(atr.reshape(-1,1),tr.y.values)
    pr_skill=m.predict_proba(ate.reshape(-1,1))[:,1]
    auc=roc_auc_score(te.y.values,pr_skill)
    lo,hi=boot_auc(te.y.values,pr_skill)
    summary["skill_adv"]={"auc":float(auc),"ci95":[lo,hi],"n_test":len(te),
                          "brier":float(brier_score_loss(te.y.values,pr_skill)),
                          "coef":float(m.coef_[0,0])}
    print(f"skill_adv AUC={auc:.4f} CI[{lo:.4f},{hi:.4f}] n={len(te)}")

    # ---- KPL baseline reproduction ----
    kpl=pd.read_parquet(os.path.join(C.DATA,"games.parquet"))
    kpl=kpl.sort_values("date").reset_index(drop=True)
    ktr=kpl[kpl.date<pd.Timestamp("2026-07-01")].reset_index(drop=True)
    kte=kpl[kpl.date>=pd.Timestamp("2026-07-01")].reset_index(drop=True)
    # as-of hero win rates from ktr only (single cutoff, matches prior work's spirit)
    kpr=C.load_kpl_prior(ktr,date_cut=None,min_picks=10)
    def kv(df):
        out=np.zeros(len(df))
        for i,r in enumerate(df.itertuples(index=False)):
            b=r.picks_blue if isinstance(r.picks_blue,(list,np.ndarray)) else []
            rd=r.picks_red if isinstance(r.picks_red,(list,np.ndarray)) else []
            v1=sum(kpr.get(int(h),0.0) for h in b); v2=sum(kpr.get(int(h),0.0) for h in rd)
            out[i]=v1-v2
        return out
    elotr=ktr.elo_diff_blue.values.astype(float) if "elo_diff_blue" in ktr.columns else np.zeros(len(ktr))
    elote=kte.elo_diff_blue.values.astype(float) if "elo_diff_blue" in kte.columns else np.zeros(len(kte))
    kvtr,kvte=kv(ktr),kv(kte)
    kres={}
    for nm,Xtr,Xte in [("elo_only",elotr.reshape(-1,1),elote.reshape(-1,1)),
                       ("v_only",kvtr.reshape(-1,1),kvte.reshape(-1,1)),
                       ("elo_v",np.column_stack([elotr,kvtr]),np.column_stack([elote,kvte]))]:
        mm=LogisticRegression(solver="lbfgs",max_iter=2000).fit(Xtr,ktr.blue_win.values)
        pp=mm.predict_proba(Xte)[:,1]
        kres[nm]={"auc":float(roc_auc_score(kte.blue_win.values,pp)),
                  "brier":float(brier_score_loss(kte.blue_win.values,pp))}
        print(f"KPL {nm}: AUC={kres[nm]['auc']:.4f} n_test={len(kte)}")
    summary["kpl_baseline"]={"train_cut":"2026-07-01","n_train":len(ktr),"n_test":len(kte),
                             "models":kres,
                             "readme_reference":"Elo-only 0.615, Elo+picks ~0.613, ensemble 0.608"}
    summary["headline"]={
        "dapan_lineup_v_auc":0.5107,
        "dapan_lineup_v_ci":[0.4875,0.5348],
        "dapan_skill_adv_auc":float(auc),
        "kpl_lineup_auc_reference":0.608,
        "conclusion":"大盘阵容无胜负信号（AUC≈0.51），玩家个人实力有强信号（AUC≈0.64）"
    }
    with open(OUT_J,"w",encoding="utf-8") as fh:
        json.dump(summary,fh,ensure_ascii=False,indent=2,default=float)
    print("WROTE",OUT_J)

if __name__=="__main__": main()
