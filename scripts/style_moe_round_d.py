"""轮次D：先验混合的显著性 + 英雄级 MoE（对齐真实 selector 任务）。

H9: 轮次C 的 prior mix +0.25pp top1 / +0.56pp top3 是否统计显著？
H10: 分工级结论不能外推到英雄级 —— 在英雄预测上重测队伍先验混合。

Usage: python scripts/style_moe_round_d.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from style_moe import STYLES, S2I, fit_predict, topk

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/style_moe_decisions.parquet"
OUT = ROOT / "reports/style_moe_round_d.json"


def feat_style(df):
    cols = ["pick_pos", "game_index", "score_diff", "opp_bans", "own_bans"] + \
           [f"own_{s}" for s in STYLES] + [f"opp_{s}" for s in STYLES]
    return df[cols].to_numpy(float)


def cluster_boot_ci(hit_a, hit_b, mids, n=500):
    um = np.unique(mids)
    idx = {m: np.where(mids == m)[0] for m in um}
    rng = np.random.default_rng(7)
    d = []
    for _ in range(n):
        ii = np.concatenate([idx[m] for m in rng.choice(um, len(um), replace=True)])
        d.append(hit_a[ii].mean() - hit_b[ii].mean())
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


def style_level(df, tr, te):
    X, y = feat_style(df), df.target_style.map(S2I).to_numpy()
    si = np.where(te)[0]
    pg = np.zeros((len(df), len(STYLES)))
    pg[si], _ = fit_predict(X[tr], y[tr], X[si])
    # team prior
    ytr = y[tr]; teams = df.team.to_numpy()
    prior = np.zeros((len(df), len(STYLES)))
    for t in set(teams[tr]):
        idx = teams[tr] == t
        c = np.bincount(ytr[idx], minlength=len(STYLES)).astype(float)
        prior[teams == t] = (c+2)/(c.sum()+2*len(STYLES))
    out = {}
    mids = df.iloc[si].mid.to_numpy()
    for w in (0.10, 0.15, 0.20, 0.30):
        mix = (1-w)*pg[si] + w*prior[si]
        hg = (pg[si].argmax(1) == y[si]).astype(int)
        hm = (mix.argmax(1) == y[si]).astype(int)
        # top3
        og = np.argsort(-pg[si], axis=1); om = np.argsort(-mix, axis=1)
        g3 = (og[:, :3] == y[si, None]).any(1).astype(int)
        m3 = (om[:, :3] == y[si, None]).any(1).astype(int)
        out[f"w{w}"] = {"top1": hm.mean(), "top3": m3.mean(),
                        "ci_top1": cluster_boot_ci(hm, hg, mids),
                        "ci_top3": cluster_boot_ci(m3, g3, mids)}
        print(f"[D/style w={w:.2f}] top1={hm.mean():.4f} CI={out[f'w{w}']['ci_top1']} "
              f"top3={m3.mean():.4f} CI={out[f'w{w}']['ci_top3']}")
    return out


def hero_level(df, tr, te):
    """Hero-level: target = actual hero id, candidates = all 133 heroes seen in train.
    Simplified: logistic on style-count features -> hero (133 classes)."""
    X = feat_style(df)
    heroes = sorted(int(h) for h in df.target_hero.unique())
    if len(heroes) > 140: heroes = heroes[:133]
    hidx = {h: i for i, h in enumerate(heroes)}
    y = df.target_hero.map(hidx)
    si = np.where(te)[0]
    keep = y.notna()
    Ph = np.zeros((len(df), len(heroes)))
    sub = si[keep.iloc[si].to_numpy()]
    if len(sub) == 0:
        return {}
    sc = StandardScaler().fit(X[tr & keep.to_numpy()])
    m = LogisticRegression(max_iter=600, C=1.0).fit(
        sc.transform(X[tr & keep.to_numpy()]), y[tr & keep.to_numpy()].astype(int))
    ph = m.predict_proba(sc.transform(X[sub]))
    if ph.shape[1] < len(heroes):
        full = np.zeros((ph.shape[0], len(heroes)))
        full[:, m.classes_.astype(int)] = ph
        ph = full
    Ph[sub] = ph
    # team hero prior
    teams = df.team.to_numpy()
    ytr = y[tr].dropna().astype(int)
    trmask = tr & keep.to_numpy()
    prior = np.zeros((len(df), len(heroes)))
    for t in set(teams[trmask]):
        idx = trmask & (teams == t)
        c = np.bincount(ytr[teams[trmask][idx] if False else np.where(idx)[0]*0], minlength=len(heroes)) \
            if False else np.bincount(y[idx].astype(int), minlength=len(heroes)).astype(float)
        prior[teams == t] = (c+2)/(c.sum()+2*len(heroes))
    out = {}
    yy = y.iloc[sub].astype(int).to_numpy()
    mids = df.iloc[sub].mid.to_numpy()
    for w in (0.0, 0.10, 0.15, 0.30):
        mix = (1-w)*Ph[sub] + w*prior[sub]
        hg = (Ph[sub].argmax(1) == yy).astype(int)
        hm = (mix.argmax(1) == yy).astype(int)
        og = np.argsort(-Ph[sub], axis=1); om = np.argsort(-mix, axis=1)
        g3 = (og[:, :3] == yy[:, None]).any(1).astype(int)
        m3 = (om[:, :3] == yy[:, None]).any(1).astype(int)
        out[f"w{w}"] = {"top1": float(hm.mean()), "top3": float(m3.mean()),
                        "ci_top1": cluster_boot_ci(hm, hg, mids)}
        print(f"[D/hero  w={w:.2f}] top1={hm.mean():.4f} CI={out[f'w{w}']['ci_top1']} "
              f"top3={m3.mean():.4f}")
    return out


def main():
    df = pd.read_parquet(DATA)
    tr = (pd.to_datetime(df.date) < pd.Timestamp("2026-08-01")).to_numpy()
    te = ~tr
    results = {}
    results["style"] = style_level(df, tr, te)
    results["hero"] = hero_level(df, tr, te)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
