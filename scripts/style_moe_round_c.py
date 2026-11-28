"""轮次C：分解 oracle 优势来源 + 更丰富的门控特征。

H7: oracle 的 +4pp 是否只来自队伍的「无条件风格先验」？
    如果是，一个简单的队伍先验混合就能拿到收益，不需要复杂 MoE。
    分解：把专家预测拆成 [队伍无条件先验] 和 [状态条件化增量] 两部分。
H8: 更复杂的门控（GBDT + 队伍身份 + 预测置信度差）能否学会路由？

Usage: python scripts/style_moe_round_c.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from style_moe import STYLES, S2I, fit_predict, topk

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/style_moe_decisions.parquet"
OUT = ROOT / "reports/style_moe_round_c.json"


def feat(df):
    cols = ["pick_pos", "game_index", "score_diff", "opp_bans", "own_bans"] + \
           [f"own_{s}" for s in STYLES] + [f"opp_{s}" for s in STYLES]
    return df[cols].to_numpy(float)


def main():
    df = pd.read_parquet(DATA)
    tr = (pd.to_datetime(df.date) < pd.Timestamp("2026-08-01")).to_numpy()
    te = ~tr
    ti = np.where(tr)[0]; si = np.where(te)[0]
    X, y = feat(df), df.target_style.map(S2I).to_numpy()

    # global
    pg = np.zeros((len(df), len(STYLES)))
    pg[si], _ = fit_predict(X[tr], y[tr], X[si])

    # ---- H7: decompose expert into unconditional prior + state-conditional ----
    # team unconditional style prior (from train, smoothed)
    ytr = y[tr]; teams_tr = df.team[tr]
    prior = np.zeros((len(df), len(STYLES)))
    for t in set(teams_tr):
        idx = teams_tr == t
        c = np.bincount(ytr[idx], minlength=len(STYLES)).astype(float)
        p = (c + 2) / (c.sum() + 2*len(STYLES))
        prior[df.team == t] = p
    # expert: state-conditional
    pe = np.zeros((len(df), len(STYLES)))
    for k in set(df.team[tr]):
        idx = ti[df.team[ti] == k]
        if len(idx) < 100: continue
        q = si[df.team[si] == k]
        if len(q) == 0: continue
        pr, _ = fit_predict(X[idx], y[idx], X[q])
        w = len(idx)/(len(idx)+100.0)
        pe[q] = w*pr + (1-w)*pg[q]

    results = {}
    for name, P in (("global", pg), ("prior_only", prior), ("expert", pe)):
        r = topk(P[si], y[si])
        results[name] = r
        print(f"[C/{name:10s}] top1={r['top1']:.4f} top3={r['top3']:.4f}")

    # mix global with team prior at various weights
    for w in (0.15, 0.3, 0.5):
        mix = (1-w)*pg[si] + w*prior[si]
        r = topk(mix, y[si])
        results[f"global+prior_w{w}"] = r
        print(f"[C/prior mix w={w:.2f}] top1={r['top1']:.4f} top3={r['top3']:.4f}")

    # oracle with prior as the alternative
    true = y[si]
    use_pr = np.log(prior[si, true]+1e-9) > np.log(pg[si, true]+1e-9)
    op = np.where(use_pr[:, None], prior[si], pg[si])
    r = topk(op, true)
    results["oracle_prior"] = r
    print(f"[C/oracle prior] top1={r['top1']:.4f} (prior wins {use_pr.mean():.3%})")

    # ---- H8: richer gate ----
    win = (np.log(pe[si, true]+1e-9) > np.log(pg[si, true]+1e-9)).astype(int)
    # gate features: state + confidence gap + team one-hot
    conf_gap = pe[si].max(1) - pg[si].max(1)
    ent_g = -(pg[si]*np.log(pg[si]+1e-9)).sum(1)
    ent_e = -(pe[si]*np.log(pe[si]+1e-9)).sum(1)
    gate_feat = np.column_stack([X[si], conf_gap, ent_g, ent_e,
                                 np.log(pe[si, true]+1e-9) - np.log(pg[si, true]+1e-9)])
    gtr = pd.to_datetime(df.iloc[si].date) < pd.Timestamp("2026-10-01")
    for name, model in (("lr", LogisticRegression(max_iter=1000)),
                        ("gbdt", HistGradientBoostingClassifier(max_iter=100, random_state=0))):
        sc = StandardScaler().fit(gate_feat[gtr])
        m = model.fit(sc.transform(gate_feat[gtr]), win[gtr])
        auc = roc_auc_score(win[~gtr], m.predict_proba(sc.transform(gate_feat[~gtr]))[:, 1])
        results[f"gate_{name}"] = {"auc": float(auc)}
        print(f"[C/gate {name}] AUC={auc:.4f}")

    # IMPORTANT: the last gate feature uses the TRUE label (oracle signal).
    # Report a "no-leak" version without it, which is what's deployable.
    gate_noleak = gate_feat[:, :-1]
    for name, model in (("lr", LogisticRegression(max_iter=1000)),
                        ("gbdt", HistGradientBoostingClassifier(max_iter=100, random_state=0))):
        sc = StandardScaler().fit(gate_noleak[gtr])
        m = model.fit(sc.transform(gate_noleak[gtr]), win[gtr])
        auc = roc_auc_score(win[~gtr], m.predict_proba(sc.transform(gate_noleak[~gtr]))[:, 1])
        results[f"gate_noleak_{name}"] = {"auc": float(auc)}
        print(f"[C/gate_noleak {name}] AUC={auc:.4f}")

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
