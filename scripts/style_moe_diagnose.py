"""诊断：oracle 门控的优势来自哪里，以及它是否可从状态特征学习。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from style_moe import DATA, STYLES, S2I, features, fit_predict

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/style_moe_diagnose.json"


def main():
    df = pd.read_parquet(DATA)
    tr = (pd.to_datetime(df.date) < pd.Timestamp("2026-08-01")).to_numpy()
    te = ~tr
    ti = np.where(tr)[0]; si = np.where(te)[0]
    X, y = features(df), df.target_style.map(S2I).to_numpy()
    pg = np.zeros((len(df), len(STYLES)))
    pg[si], _ = fit_predict(X[tr], y[tr], X[si])
    key = df["team"].to_numpy()
    pe = np.zeros((len(df), len(STYLES))); present = np.zeros(len(df), bool)
    for k in set(key[tr]):
        idx = ti[key[ti] == k]
        if len(idx) < 100: continue
        q = si[key[si] == k]
        if len(q) == 0: continue
        pr, _ = fit_predict(X[idx], y[idx], X[q])
        w = len(idx)/(len(idx)+100.0)
        pe[q] = w*pr + (1-w)*pg[q]; present[q] = True

    # where does expert beat global on the TRUE label?
    m = present[si]
    q = si[m]
    true = y[q]
    p_corr_g = pg[q, true]; p_corr_e = pe[q, true]
    win_exp = p_corr_e > p_corr_g
    print(f"[diag] decisions with expert: {m.sum()}/{len(si)}; expert assigns higher true-label prob in "
          f"{win_exp.mean():.3%}")
    print(f"[diag] mean P(correct label): global={p_corr_g.mean():.4f} expert={p_corr_e.mean():.4f}")
    print(f"[diag] expert gain when it wins: +{(p_corr_e[win_exp]-p_corr_g[win_exp]).mean():.4f}; "
          f"loss when it loses: {(p_corr_e[~win_exp]-p_corr_g[~win_exp]).mean():.4f}")

    # Can we predict win_exp from STATE features? (the gate problem)
    gw = win_exp.astype(int)
    Xg = X[q]
    gtr = pd.to_datetime(df.iloc[q].date) < pd.Timestamp("2026-10-01")
    if gtr.sum() > 100 and (~gtr).sum() > 50:
        sc = StandardScaler().fit(Xg[gtr])
        mdl = LogisticRegression(max_iter=1000).fit(sc.transform(Xg[gtr]), gw[gtr])
        auc = roc_auc_score(gw[~gtr], mdl.predict_proba(sc.transform(Xg[~gtr]))[:, 1])
        print(f"[diag] gate predictability (state -> expert-wins) test AUC = {auc:.4f} (0.5 = unlearnable)")
    else:
        auc = None

    # top1 of always-global vs oracle on the covered subset
    og = (pg[q].argmax(1) == true).mean()
    oe = (pe[q].argmax(1) == true).mean()
    oracle = np.where(win_exp[:, None], pe[q], pg[q])
    oo = (oracle.argmax(1) == true).mean()
    print(f"[diag] top1 on covered subset: global={og:.4f} expert={oe:.4f} oracle={oo:.4f}")

    payload = {"n_covered": int(m.sum()), "expert_wins_frac": float(win_exp.mean()),
               "mean_ptrue_global": float(p_corr_g.mean()), "mean_ptrue_expert": float(p_corr_e.mean()),
               "gate_predictability_auc": float(auc) if auc else None,
               "top1_global": float(og), "top1_expert": float(oe), "top1_oracle": float(oo)}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
