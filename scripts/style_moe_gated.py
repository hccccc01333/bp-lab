"""风格模仿 MoE v2：学习门控 vs 硬队伍路由 vs 全局基线。

Findings from style_moe.py: hard team routing LOSES to global (-1.9pp),
but the oracle gate (per-decision best of global/expert) is +4~7pp.  So the
experts DO carry team-specific style information; the problem is the routing.
Here we learn a gate from the decision state (not team identity alone) that
softly mixes {global, own-team expert, own-coach expert}.

Usage: python scripts/style_moe_gated.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from style_moe import DATA, STYLES, S2I, features, fit_predict, topk

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/style_moe_gated.json"


def build_expert_probs(df, tr, te):
    """Return global proba and per-route expert proba (with shrinkage) on test rows."""
    X, y = features(df), df.target_style.map(S2I).to_numpy()
    ti = np.where(tr)[0]; si = np.where(te)[0]
    pg = np.zeros((len(df), len(STYLES)))
    pg[si], _ = fit_predict(X[tr], y[tr], X[si])
    routes = {"team": df["team"].to_numpy(), "coach": df["coach"].fillna("NA").to_numpy()}
    experts = {}
    for rname, key in routes.items():
        pe = np.zeros((len(df), len(STYLES)))
        present = np.zeros(len(df), bool)
        for k in set(key[tr]):
            idx = ti[key[ti] == k]
            if len(idx) < 80:
                continue
            q = si[key[si] == k]
            if len(q) == 0:
                continue
            pr, _ = fit_predict(X[idx], y[idx], X[q])
            w = len(idx) / (len(idx) + 60.0)
            pe[q] = w * pr + (1 - w) * pg[q]
            present[q] = True
        experts[rname] = (pe, present)
    return pg, experts


def main():
    df = pd.read_parquet(DATA)
    tr = (pd.to_datetime(df.date) < pd.Timestamp("2026-08-01")).to_numpy()
    te = ~tr
    ti = np.where(tr)[0]; si = np.where(te)[0]
    X, y = features(df), df.target_style.map(S2I).to_numpy()
    pg, experts = build_expert_probs(df, tr, te)

    base = topk(pg[si], y[si])
    print(f"global                 top1={base['top1']:.4f} top3={base['top3']:.4f}")
    results = {"global": base}

    for rname, (pe, present) in experts.items():
        # fixed-weight blend of global & expert (no learned gate)
        for w in (0.25, 0.5, 0.75):
            mix = np.where(present[:, None], w * pe + (1 - w) * pg, pg)
            r = topk(mix[si], y[si])
            print(f"{rname} fixed w={w:.2f}       top1={r['top1']:.4f} top3={r['top3']:.4f}")
            results[f"{rname}_fix{w}"] = r

    # learned gate: logistic on [global proba, expert proba, state, correctness history]
    # use a held-out slice of TRAIN to fit the gate, apply to test (no leakage)
    gate_tr = ti[-4000:]
    gate_fit = ti[:-4000]
    pgt, expt = {}, {}
    for rname, (pe, present) in experts.items():
        pgt[rname] = np.zeros((len(df), len(STYLES)))
        pgt[rname][gate_fit], _ = fit_predict(X[gate_fit], y[gate_fit], X[gate_fit])
    # Simpler: learn a per-route scalar gate weight on train via log-likelihood
    # fit on a slice disjoint from the expert training to avoid in-sample optimism.
    for rname, (pe, present) in experts.items():
        # fit gate on gate_tr using experts retrained on gate_fit only
        pe2 = np.zeros((len(df), len(STYLES)))
        pres2 = np.zeros(len(df), bool)
        key = df["team"].to_numpy() if rname == "team" else df["coach"].fillna("NA").to_numpy()
        for k in set(key[gate_fit]):
            idx = gate_fit[key[gate_fit] == k]
            if len(idx) < 60: continue
            q = gate_tr[key[gate_tr] == k]
            if len(q) == 0: continue
            pr, _ = fit_predict(X[idx], y[idx], X[q])
            ww = len(idx)/(len(idx)+60.0)
            pe2[q] = ww*pr + (1-ww)*pgt[rname][q]
            pres2[q] = True
        m = pres2[gate_tr]
        if m.sum() < 100:
            continue
        # optimize scalar alpha: score = log((1-a)*pg + a*pe)
        best_a, best_ll = 0.0, -1e18
        for a in np.linspace(0, 1, 21):
            s = (1-a)*pgt[rname][gate_tr] + a*pe2[gate_tr]
            ll = np.log(s[np.arange(m.sum()), y[gate_tr][m]] + 1e-9).sum()
            if ll > best_ll: best_ll, best_a = ll, a
        mix = np.where(present[:, None], best_a*pe + (1-best_a)*pg, pg)
        r = topk(mix[si], y[si])
        print(f"{rname} learned gate a={best_a:.2f}  top1={r['top1']:.4f} top3={r['top3']:.4f}")
        results[f"{rname}_gate"] = {**r, "alpha": best_a}

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
