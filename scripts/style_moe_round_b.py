"""轮次B：检验 oracle 优势的显著性 + 排除模型容量不足 + 超参数网格。

H4: oracle 的 +4pp 优势可能不显著 —— 按比赛聚类 bootstrap 配对差
H5: LogisticRegression 线性模型容量不足 —— 换 GBDT/MLP 重测
H6: shrink / min_expert 超参数 —— 网格搜索

Usage: python scripts/style_moe_round_b.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from style_moe import STYLES, S2I, fit_predict, topk

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/style_moe_decisions.parquet"
OUT = ROOT / "reports/style_moe_round_b.json"


def feat(df):
    cols = ["pick_pos", "game_index", "score_diff", "opp_bans", "own_bans"] + \
           [f"own_{s}" for s in STYLES] + [f"opp_{s}" for s in STYLES]
    return df[cols].to_numpy(float)


def predict_fn(kind):
    if kind == "lr":
        return fit_predict
    def gb(Xtr, ytr, Xte, C=1.0):
        m = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                           learning_rate=0.08, l2_regularization=1.0,
                                           random_state=0)
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)
        if p.shape[1] < len(STYLES):
            full = np.zeros((p.shape[0], len(STYLES)))
            full[:, m.classes_.astype(int)] = p
            p = full
        return p, m
    return gb


def one_split(df, tr, te, fp, min_expert, shrink, need_boot=False):
    X, y = feat(df), df.target_style.map(S2I).to_numpy()
    ti = np.where(tr)[0]; si = np.where(te)[0]
    pg = np.zeros((len(df), len(STYLES)))
    pg[si], _ = fp(X[tr], y[tr], X[si])
    pe = np.zeros((len(df), len(STYLES)))
    for k in set(df.team[tr]):
        idx = ti[df.team[ti] == k]
        if len(idx) < min_expert: continue
        q = si[df.team[si] == k]
        if len(q) == 0: continue
        pr, _ = fp(X[idx], y[idx], X[q])
        w = len(idx)/(len(idx)+shrink)
        pe[q] = w*pr + (1-w)*pg[q]
    corr_e = np.log(pe[si, y[si]]+1e-9) > np.log(pg[si, y[si]]+1e-9)
    orc = np.where(corr_e[:, None], pe[si], pg[si])
    hit_g = (pg[si].argmax(1) == y[si]).astype(int)
    hit_e = (pe[si].argmax(1) == y[si]).astype(int)
    hit_o = (orc.argmax(1) == y[si]).astype(int)
    out = {"global": float(hit_g.mean()), "expert": float(hit_e.mean()),
           "oracle": float(hit_o.mean()), "winfrac": float(corr_e.mean())}
    if need_boot:
        # cluster bootstrap by match_id
        mids = df.iloc[si].mid.to_numpy()
        um = np.unique(mids)
        midx = {m: np.where(mids == m)[0] for m in um}
        rng = np.random.default_rng(42)
        dg, de, do = [], [], []
        for _ in range(400):
            pick = rng.choice(um, len(um), replace=True)
            ii = np.concatenate([midx[m] for m in pick])
            dg.append(hit_g[ii].mean()); de.append(hit_e[ii].mean()); do.append(hit_o[ii].mean())
        def ci(a, b):
            d = np.array(a) - np.array(b)
            return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
        out["boot_expert_minus_global"] = ci(de, dg)
        out["boot_oracle_minus_global"] = ci(do, dg)
        out["n_clusters"] = len(um)
    return out


def main():
    df = pd.read_parquet(DATA)
    tr = (pd.to_datetime(df.date) < pd.Timestamp("2026-08-01")).to_numpy()
    te = ~tr
    results = {}

    # H5: model capacity
    for kind, fp in (("lr", predict_fn("lr")), ("gbdt", predict_fn("gb"))):
        r = one_split(df, tr, te, fp, 100, 100, need_boot=(kind == "lr"))
        results[f"model_{kind}"] = r
        print(f"[B/model {kind:5s}] global={r['global']:.4f} expert={r['expert']:.4f} "
              f"oracle={r['oracle']:.4f} winfrac={r['winfrac']:.3f}")
        if "boot_oracle_minus_global" in r:
            print(f"  boot Δexpert-global={r['boot_expert_minus_global']} "
                  f"Δoracle-global={r['boot_oracle_minus_global']} ({r['n_clusters']} clusters)")

    # H6: hyperparameter grid (LR only, faster)
    grid = []
    for me in (50, 100, 200, 400):
        for sh in (20, 60, 100, 300):
            r = one_split(df, tr, te, predict_fn("lr"), me, sh)
            grid.append({"min_expert": me, "shrink": sh,
                         "global": r["global"], "expert": r["expert"], "oracle": r["oracle"]})
    G = pd.DataFrame(grid)
    results["grid"] = G.to_dict("records")
    print(f"[B/grid] best expert (max expert-global):")
    G["delta"] = G["expert"] - G["global"]
    print(G.nlargest(5, "delta")[["min_expert", "shrink", "global", "expert", "delta"]].to_string(index=False))
    print(f"[B/grid] expert>global in {(G.delta>0).sum()}/{len(G)} settings; "
          f"best delta={G.delta.max():+.4f}")

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
