"""Calibrate 赛事 marginal-gain lineup value into win probabilities, WITH shrinkage.

Raw 赛事 win_rate has tiny-sample artifacts (6% exactly 1.0, pick_rate ~0.008).
Apply empirical-Bayes shrinkage using pick_rate as sample-size proxy:
    wr_shrunk = (wr * pick_rate + 0.5 * k) / (pick_rate + k)
Tune k on train, report test AUC/Brier. Then model P(win)=sigmoid(a+b*V).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]


def build_daily(daily, bracket="赛事"):
    sub = daily[daily.bracket == bracket].copy()
    piv_wr = sub.pivot_table(index="date", columns="hero_id", values="win_rate", aggfunc="last")
    piv_pr = sub.pivot_table(index="date", columns="hero_id", values="pick_rate", aggfunc="last").reindex(columns=piv_wr.columns)
    dd = pd.to_datetime(piv_wr.index).values.astype("datetime64[D]")
    hcol = {int(h): i for i, h in enumerate(piv_wr.columns)}
    return dd, hcol, piv_wr.values, piv_pr.values


def date_idx(dd, date_str, strict=True):
    gdn = pd.to_datetime(str(date_str)[:10]).to_datetime64().astype("datetime64[D]")
    return int(np.searchsorted(dd, np.array([gdn]), side="left" if strict else "right")[0] - 1)


def shrunk_gain(wr, pr, k):
    if not np.isfinite(wr) or not np.isfinite(pr): return 0.0
    w = (wr * pr + 0.5 * k) / (pr + k) if (pr + k) > 0 else 0.5
    return float(w - 0.5)


def main():
    daily = pd.read_parquet(ROOT / "data/processed/91m/hero_daily.parquet")
    dd, hcol, WR, PR = build_daily(daily, "赛事")
    g = pd.read_parquet(ROOT / "data/processed/games.parquet")
    g = g[(g["ban_count"] == 5) & (g["date"] >= "2024-10-01")].copy()
    h = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    role_by_id = dict(zip(h.hero_id.astype(int), h.role.astype(str)))
    p = np.load(ROOT / "data/processed/91m/matchup_prior.npz", allow_pickle=True)
    mpos = {int(x): i for i, x in enumerate(p["hero_ids"])}
    mrole = {str(r): i for i, r in enumerate(p["role_names"])}
    mres = p["prior_residual_shrunk"]

    # cache per-game hero index sets
    game_rows = []
    for r in g.itertuples(index=False):
        j = date_idx(dd, str(r.date)[:10], strict=True)
        if j < 0: continue
        bp = [int(x) for x in r.picks_blue]; br = [int(x) for x in r.picks_red]
        res = 0.0
        rb_ = [role_by_id.get(x, "unknown") for x in bp]; rr_ = [role_by_id.get(x, "unknown") for x in br]
        for rb, xb in zip(rb_, bp):
            if rb not in mrole or xb not in mpos: continue
            for rr, xr in zip(rr_, br):
                if rr == rb and xr in mpos:
                    res += float(mres[mrole[rb], mpos[xb], mpos[xr]])
        game_rows.append((j, bp, br, res, float(r.blue_win), str(r.date)[:10], str(r.match_id)))

    tr = [x for x in game_rows if x[5] < "2026-10-01"]
    te = [x for x in game_rows if "2026-10-01" <= x[5] < "2026-11-01"]
    print(f"[data] train={len(tr)} test={len(te)}", flush=True)

    def feat(row, k, use_res=False):
        j, bp, br, res, y, _, _ = row
        v = sum(shrunk_gain(WR[j,hcol[x]], PR[j,hcol[x]], k) for x in bp if x in hcol) - \
            sum(shrunk_gain(WR[j,hcol[x]], PR[j,hcol[x]], k) for x in br if x in hcol)
        return [v, res] if use_res else [v]

    # tune k on train (inner: fit on first 80% of train, eval on last 20%)
    split = int(len(tr)*0.8)
    best_k, best_auc = None, -1
    for k in [0.05, 0.08, 0.10, 0.12, 0.15, 0.2, 0.35]:
        Xtr = np.array([feat(r,k) for r in tr[:split]]); ytr = np.array([r[4] for r in tr[:split]])
        Xva = np.array([feat(r,k) for r in tr[split:]]); yva = np.array([r[4] for r in tr[split:]])
        lr = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
        auc = roc_auc_score(yva, lr.predict_proba(Xva)[:,1])
        if auc > best_auc: best_k, best_auc = k, auc
        print(f"  k={k:.3f} inner_auc={auc:.4f}", flush=True)
    print(f"[tune] best k={best_k} inner_auc={best_auc:.4f}", flush=True)

    report = {"train_n":len(tr),"test_n":len(te),"best_k":best_k,"bracket":"赛事"}
    for name, feats, use_res in [("winrate_only",None,False),("winrate+matchup",None,True)]:
        Xtr=np.array([feat(r,best_k,use_res) for r in tr]); ytr=np.array([r[4] for r in tr])
        Xte=np.array([feat(r,best_k,use_res) for r in te]); yte=np.array([r[4] for r in te])
        lr=LogisticRegression(max_iter=1000).fit(Xtr,ytr)
        pte=lr.predict_proba(Xte)[:,1]
        auc=roc_auc_score(yte,pte); brier=brier_score_loss(yte,pte)
        report[name]={"intercept":float(lr.intercept_[0]),"coef":lr.coef_[0].tolist(),"test_auc":float(auc),"test_brier":float(brier)}
        print(f"[{name}] a={lr.intercept_[0]:.3f} coef={lr.coef_[0].round(3).tolist()} AUC={auc:.4f} brier={brier:.4f}",flush=True)

    # calibration bins
    lr=LogisticRegression(max_iter=1000).fit(np.array([feat(r,best_k) for r in tr]),np.array([r[4] for r in tr]))
    pte=lr.predict_proba(np.array([feat(r,best_k) for r in te]))[:,1]; yte=np.array([r[4] for r in te])
    calib=[]
    for lo,hi in zip([0,.3,.4,.5,.6,.7,1.0],[.3,.4,.5,.6,.7,1.0]):
        m=(pte>=lo)&(pte<hi) if hi<1 else (pte>=lo)
        if m.sum()>=20: calib.append({"bin":[lo,hi],"n":int(m.sum()),"pred":float(pte[m].mean()),"actual":float(yte[m].mean())})
    report["calibration"]=calib
    print("[calib]"," ".join(f"{c['bin'][0]:.1f}:{c['pred']:.2f}/{c['actual']:.2f}" for c in calib),flush=True)

    out={"intercept":float(lr.intercept_[0]),"coef":float(lr.coef_[0][0]),"shrink_k":best_k,
         "bracket":"赛事","train_n":len(tr),"test_auc":report["winrate_only"]["test_auc"]}
    Path("data/models/lineup_win_model.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    Path("reports/lineup_win_calibration.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print("[out] data/models/lineup_win_model.json reports/lineup_win_calibration.json")


if __name__=="__main__":main()
