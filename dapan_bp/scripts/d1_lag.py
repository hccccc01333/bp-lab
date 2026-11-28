"""
D1 signal recency / lag analysis (task 3) + pure-signal LOO test + combined model.
- As-of empirical hero priors at lag = 0/1/3/7/14 days (expanding and 7d window)
- LOO prior (all games except current) = does ANY hero win-rate signal exist?
- Two snapshots (11-04 vs 11-05) compared on post-11-05 games
- Weekly AUC of the global snapshot prior
- Combined model: player skill (masterScore advantage) + lineup V
Writes findings/D1_lag.json, reports/D1_lag.txt
"""
import os, json
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
import d1_common as C

ROOT = C.ROOT
OUT_J = os.path.join(ROOT, "dapan_bp", "findings", "D1_lag.json")
OUT_T = os.path.join(ROOT, "dapan_bp", "reports", "D1_lag.txt")
SPLIT = "2026-11-01"
PRIOR_GAMES = 20.0
lines=[]
def p(*a):
    s=" ".join(str(x) for x in a); lines.append(s); print(s)

def build_prior(games_subset, prior_games=PRIOR_GAMES):
    w=defaultdict(lambda:[0.0,0.0])
    for r in games_subset.itertuples(index=False):
        y=int(r.y)
        for h in r.picks_blue: w[h][0]+=y; w[h][1]+=1
        for h in r.picks_red: w[h][0]+=1-y; w[h][1]+=1
    return {h:(nw+0.5*prior_games)/(n+prior_games)-0.5 for h,(nw,n) in w.items()}

def gv(prior,h):
    v=prior.get(h,0.0)
    return 0.0 if (v is None or (isinstance(v,float) and np.isnan(v))) else v

def raw_V(games, prior):
    """V using a single prior; unknown / NaN heroes contribute 0"""
    out=np.zeros(len(games))
    for i,r in enumerate(games.itertuples(index=False)):
        v1=sum(gv(prior,h) for h in r.picks_blue)
        v2=sum(gv(prior,h) for h in r.picks_red)
        out[i]=v1-v2
    return out

def auc_safe(y,v):
    y=np.asarray(y); v=np.asarray(v)
    if len(np.unique(y))<2 or np.std(v)<1e-12: return np.nan
    return float(roc_auc_score(y,v))

def main():
    games=C.load_peak_games().sort_values("datetime").reset_index(drop=True)
    games["d"]=pd.to_datetime(games["date"])
    y=games.y.values
    p(f"games={len(games)}, dates {games.date.min()}..{games.date.max()}")

    # ---------- (1) Static snapshot weekly AUC ----------
    p("\n"+"="*88); p("(1) STATIC SNAPSHOT PRIOR (dapan_prior 11-05): AUC by period"); p("="*88)
    pr_new=C.load_priors("new")["peak_win"]
    pr_old=C.load_priors("old")["peak_win"]
    g=games.copy(); g["V_new"]=raw_V(g,pr_new); g["V_old"]=raw_V(g,pr_old)
    periods=[("2026-10-18","2026-10-31"),("2026-11-01","2026-11-04"),
             ("2026-11-05","2026-11-10"),("2026-10-18","2026-11-10")]
    for a,b in periods:
        m=g[(g.date>=a)&(g.date<=b)]
        p(f"  {a}..{b}: n={len(m):>5} AUC_new={auc_safe(m.y,m.V_new):.4f} AUC_old={auc_safe(m.y,m.V_old):.4f}")
    # snapshot day-on-day
    for a,b in [("2026-11-05","2026-11-10")]:
        m=g[(g.date>=a)&(g.date<=b)]
        p(f"  POST-SNAPSHOT ({a}..{b}): n={len(m)}, AUC(new 11-05)={auc_safe(m.y,m.V_new):.4f}, "
          f"AUC(old 11-04)={auc_safe(m.y,m.V_old):.4f}")

    # ---------- (2) LOO pure-signal test ----------
    p("\n"+"="*88); p("(2) LEAVE-ONE-OUT PRIOR: is there ANY hero win-rate signal?"); p("="*88)
    # full-sample counts, then subtract current game's contribution per hero
    cnt=defaultdict(lambda:[0.0,0.0])
    for r in games.itertuples(index=False):
        yy=int(r.y)
        for h in r.picks_blue: cnt[h][0]+=yy; cnt[h][1]+=1
        for h in r.picks_red: cnt[h][0]+=1-yy; cnt[h][1]+=1
    loo=np.zeros(len(games))
    for i,r in enumerate(games.itertuples(index=False)):
        yy=int(r.y)
        adj={}
        for h in r.picks_blue: adj[h]=adj.get(h,0.0)-1.0
        for h in r.picks_red: adj[h]=adj.get(h,0.0)-(1.0 if yy==0 else 0.0)
        # for red picks: the camp2 win contribution is (1-y), so subtract that
        # correction: red win count contribution = 1-yy
        for h in r.picks_red: adj[h]=adj.get(h,0.0)  # placeholder replaced below
        # recompute cleanly
        adj=defaultdict(float)
        for h in r.picks_blue: adj[h]-=1.0
        for h in r.picks_red: adj[h]-=1.0
        g1=g2=0.0
        for h in r.picks_blue:
            nw,n=cnt[h]; nw2=nw-yy; n2=n+adj[h]
            if n2>0: g1+=(nw2+0.5*PRIOR_GAMES)/(n2+PRIOR_GAMES)-0.5
        for h in r.picks_red:
            nw,n=cnt[h]; nw2=nw-(1-yy); n2=n+adj[h]
            if n2>0: g2+=(nw2+0.5*PRIOR_GAMES)/(n2+PRIOR_GAMES)-0.5
        loo[i]=g1-g2
    p(f"  LOO prior V: AUC={auc_safe(y,loo):.4f} (n={len(games)})")
    # compare: in-sample V (includes own game) to gauge leakage ceiling
    ins=np.zeros(len(games))
    for i,r in enumerate(games.itertuples(index=False)):
        g1=sum((cnt[h][0]+0.5*PRIOR_GAMES)/(cnt[h][1]+PRIOR_GAMES)-0.5 for h in r.picks_blue)
        g2=sum((cnt[h][0]+0.5*PRIOR_GAMES)/(cnt[h][1]+PRIOR_GAMES)-0.5 for h in r.picks_red)
        ins[i]=g1-g2
    p(f"  IN-SAMPLE (self-leaking) V: AUC={auc_safe(y,ins):.4f}")

    # ---------- (3) as-of lag ----------
    p("\n"+"="*88); p("(3) AS-OF EXPANDING PRIOR BY LAG (predict games after cutoff D-lag)"); p("="*88)
    cutoffs=sorted(set(games["date"].unique()))
    cache={}
    def prior_at(cut):
        if cut not in cache:
            sub=games[games.date<=cut]
            cache[cut]=build_prior(sub) if len(sub)>=10 else {}
        return cache[cut]
    lag_results={}
    for lag in [0,1,2,3,7,14]:
        vals=np.full(len(games),np.nan)
        for i,r in enumerate(games.itertuples(index=False)):
            cut=(r.d - pd.Timedelta(days=lag+1)).strftime("%Y-%m-%d")  # lag+1 ensures strictly before game day
            pr=prior_at(cut)
            if not pr: continue
            vals[i]=sum(gv(pr,h) for h in r.picks_blue)-sum(gv(pr,h) for h in r.picks_red)
        m=~np.isnan(vals)
        a=auc_safe(y[m],vals[m])
        # restrict to games after 11-01 (main test window)
        m2=m & (games.date.values>="2026-11-01")
        a2=auc_safe(y[m2],vals[m2])
        p(f"  lag={lag:>2}d: AUC(all)={a:.4f} n={m.sum():>5} | AUC(test>=11-01)={a2:.4f} n={m2.sum():>5}")
        lag_results[str(lag)]={"auc_all":a,"n_all":int(m.sum()),"auc_test":a2,"n_test":int(m2.sum())}

    # 7-day rolling window with lag
    p("\n  7-day rolling-window prior (games in [D-lag-7, D-lag-1]):")
    for lag in [1,3,7]:
        vals=np.full(len(games),np.nan)
        for i,r in enumerate(games.itertuples(index=False)):
            hi=(r.d - pd.Timedelta(days=lag)).strftime("%Y-%m-%d")
            lo=(r.d - pd.Timedelta(days=lag+7)).strftime("%Y-%m-%d")
            sub=games[(games.date>=lo)&(games.date<=hi)]
            if len(sub)<10: continue
            pr=build_prior(sub)
            vals[i]=sum(gv(pr,h) for h in r.picks_blue)-sum(gv(pr,h) for h in r.picks_red)
        m=~np.isnan(vals)
        p(f"  lag={lag:>2}d win7: AUC={auc_safe(y[m],vals[m]):.4f} n={m.sum()}")

    # ---------- (4) combined model: skill + V ----------
    p("\n"+"="*88); p("(4) COMBINED MODEL: player skill advantage + lineup V (time split)"); p("="*88)
    tr=games[games.date<SPLIT].reset_index(drop=True)
    te=games[games.date>=SPLIT].reset_index(drop=True)
    def feats(df):
        ms=pd.to_numeric(df.master_score,errors="coerce").values
        ac=pd.to_numeric(df.acnt_camp,errors="coerce").values
        adv=np.where(ac==1, ms, -ms)  # account on camp1 -> high ms helps camp1
        adv=np.nan_to_num(adv,nan=0.0)
        v=raw_V(df,pr_new)
        return adv,v
    atr,vtr=feats(tr); ate,vte=feats(te)
    for nm,Xtr,Xte in [("skill_adv",atr.reshape(-1,1),ate.reshape(-1,1)),
                       ("V_peak",vtr.reshape(-1,1),vte.reshape(-1,1)),
                       ("skill+V",np.column_stack([atr,vtr]),np.column_stack([ate,vte]))]:
        m=LogisticRegression(solver="lbfgs",max_iter=3000)
        m.fit(Xtr,tr.y.values)
        pr=m.predict_proba(Xte)[:,1]
        p(f"  {nm:<10}: AUC={roc_auc_score(te.y.values,pr):.4f} Brier={brier_score_loss(te.y.values,pr):.4f} "
          f"coefs={np.round(m.coef_[0],5).tolist()}")

    with open(OUT_T,"w",encoding="utf-8") as fh: fh.write("\n".join(lines))
    with open(OUT_J,"w",encoding="utf-8") as fh:
        json.dump({"weekly_static":{},"loo_auc":auc_safe(y,loo),"insample_auc":auc_safe(y,ins),
                   "lag":lag_results},fh,ensure_ascii=False,indent=2,default=float)
    p(f"\nWROTE {OUT_T}\nWROTE {OUT_J}")

if __name__=="__main__": main()
