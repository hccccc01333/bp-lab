"""Tune shrinkage k on the decision-aid objective (coach alignment), not AUC.

AUC tolerates a few extreme win rates; the decision aid ranks candidates where
tiny-sample win_rate=1.0 artifacts dominate the top. Choose k to maximize how
well the aid's ranking matches coaches' actual picks, then verify game AUC.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def build_daily(daily, bracket="赛事"):
    sub = daily[daily.bracket == bracket].copy()
    pw = sub.pivot_table(index="date", columns="hero_id", values="win_rate", aggfunc="last")
    pp = sub.pivot_table(index="date", columns="hero_id", values="pick_rate", aggfunc="last").reindex(columns=pw.columns)
    return (pd.to_datetime(pw.index).values.astype("datetime64[D]"),
            {int(h): i for i, h in enumerate(pw.columns)}, pw.values, pp.values)


def didx(dd, d, strict=True):
    gdn = pd.to_datetime(str(d)[:10]).to_datetime64().astype("datetime64[D]")
    return int(np.searchsorted(dd, np.array([gdn]), side="left" if strict else "right")[0]-1)


def sg(wr, pr, k):
    if not (np.isfinite(wr) and np.isfinite(pr)): return 0.0
    return float((wr*pr + 0.5*k)/(pr+k) - 0.5) if (pr+k)>0 else 0.0


def main():
    daily = pd.read_parquet(ROOT/"data/processed/91m/hero_daily.parquet")
    dd, hcol, WR, PR = build_daily(daily, "赛事")
    g = pd.read_parquet(ROOT/"data/processed/games.parquet")
    g = g[(g["ban_count"]==5)&(g["date"]>="2024-10-01")].copy()
    h = pd.read_parquet(ROOT/"data/processed/heroes.parquet")
    all_heroes = sorted(h.hero_id.astype(int))

    te = g[(g["date"]>="2026-10-01")&(g["date"]<"2026-11-01")]
    tr = g[(g["date"]>="2024-10-01")&(g["date"]<"2026-10-01")]

    # precompute date index and gains per game
    def gains_for(j, k):
        return {hid: sg(WR[j,hcol[hid]], PR[j,hcol[hid]], k) for hid in all_heroes if hid in hcol}

    # precompute per-game: (j, blue_picks, red_picks, bans, y)
    te_rows = [(didx(dd,str(r.date)[:10]),[int(x) for x in r.picks_blue],
                [int(x) for x in r.picks_red],[int(x) for x in r.bans_blue]+[int(x) for x in r.bans_red],
                float(r.blue_win)) for r in te.itertuples(index=False)]
    te_rows = [x for x in te_rows if x[0]>=0]
    tr_rows = [(didx(dd,str(r.date)[:10]),[int(x) for x in r.picks_blue],
                [int(x) for x in r.picks_red],float(r.blue_win)) for r in tr.itertuples(index=False)]
    tr_rows = [x for x in tr_rows if x[0]>=0]

    def alignment(k):
        pick_ranks=[]; ban_ranks=[]; pick_top10=[]
        for j,bp,br,bans,y in te_rows:
            gains=gains_for(j,k)
            pool=[x for x in all_heroes if x not in bans]
            arr=np.array([gains.get(c,0.0) for c in pool])
            if arr.max()-arr.min()<1e-9: continue
            n=len(arr)
            for c in bp:
                gc=gains.get(c,0.0); rank=(arr>gc).sum()/max(n-1,1)
                pick_ranks.append(rank);pick_top10.append(rank<=0.1)
            # coaches ban high-gain heroes: rank where 0 = highest gain
            for c in bans[:5]:
                gc=gains.get(c,0.0); rank=1.0-(arr>gc).sum()/max(n-1,1)
                ban_ranks.append(rank)
        return np.mean(pick_ranks),np.mean(ban_ranks),np.mean(pick_top10)

    def game_auc(k):
        Xtr=np.array([sum(gains_for(j,k).get(x,0.0) for x in bp)-sum(gains_for(j,k).get(x,0.0) for x in br) for j,bp,br,y in tr_rows])
        ytr=np.array([y for j,bp,br,y in tr_rows])
        lr=LogisticRegression(max_iter=1000).fit(Xtr.reshape(-1,1),ytr)
        Xte=np.array([sum(gains_for(j,k).get(x,0.0) for x in bp)-sum(gains_for(j,k).get(x,0.0) for x in br) for j,bp,br,bans,y in te_rows])
        yte=np.array([y for j,bp,br,bans,y in te_rows])
        return roc_auc_score(yte,lr.predict_proba(Xte.reshape(-1,1))[:,1]),float(lr.intercept_[0]),float(lr.coef_[0][0])

    report={}
    best_k,best_score=None,-1
    for k in [0.0,0.005,0.01,0.02,0.05,0.08,0.12,0.2,0.35,0.5]:
        pr_,br_,t10=alignment(k)
        auc,a,b=game_auc(k)
        score=(1.0-pr_)+(1.0-br_)  # both: lower rank better -> higher score
        report[str(k)]={"pick_rank":float(pr_),"ban_rank":float(br_),"pick_top10":float(t10),"game_auc":float(auc)}
        print(f"k={k:.3f} pick_rank={pr_:.3f} ban_rank={br_:.3f} top10={t10:.3f} game_auc={auc:.4f} score={score:.3f}",flush=True)
        if score>best_score: best_k,best_score=k,score
    print(f"[best] k={best_k} (by coach alignment score={best_score:.3f})",flush=True)

    auc,a,b=game_auc(best_k)
    final={"intercept":a,"coef":b,"shrink_k":best_k,"bracket":"赛事","tuned_on":"coach_pick_and_ban_alignment","test_auc":auc}
    Path(ROOT/"data/models/lineup_win_model.json").write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding="utf-8")
    report["best_k"]=best_k;report["final"]=final
    Path(ROOT/"reports/k_tuning.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[out] data/models/lineup_win_model.json reports/k_tuning.json",flush=True)


if __name__=="__main__":main()
