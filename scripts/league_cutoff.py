"""赛事切割：旧赛事是否拖累模仿模型？

假设 H：训练数据混入旧赛事（不同 patch/meta）会拖累当前 test 的模仿精度。
设计：固定 test = date>=2026-08-01，只改变训练窗口，比较 Top-1/Top-3。
      并在两个任务层次（分工/英雄）上重复。

窗口：
  all        : 全部 < 2026-08（基线）
  y2026      : >= 2026-01
  last2      : >= 2026-04-25（挑战者杯 + 夏季赛）
  last1      : 仅 2026 夏季赛（6-17 起，与 test 同赛事）
  patchmatch : 仅 test 中出现的 patch
  recent_N   : 按时间取最近 N 条决策

Usage: python scripts/league_cutoff.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from style_moe import STYLES, S2I

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/style_moe_decisions.parquet"
OUT = ROOT / "reports/league_cutoff.json"
STYLE_COLS = [f"own_{s}" for s in STYLES] + [f"opp_{s}" for s in STYLES]


def feat(df):
    return df[["pick_pos", "game_index", "score_diff", "opp_bans", "own_bans"] + STYLE_COLS].to_numpy(float)


def fit_eval(Xtr, ytr, Xte, yte, n_class):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(max_iter=1000, C=1.0).fit(sc.transform(Xtr), ytr.astype(int))
    p = m.predict_proba(sc.transform(Xte))
    if p.shape[1] < n_class:
        full = np.zeros((p.shape[0], n_class))
        full[:, m.classes_.astype(int)] = p
        p = full
    order = np.argsort(-p, axis=1)
    return {"top1": float((order[:, :1] == yte[:, None]).any(1).mean()),
            "top3": float((order[:, :3] == yte[:, None]).any(1).mean()),
            "n_train": len(ytr)}


def main():
    df = pd.read_parquet(DATA)
    df["dt"] = pd.to_datetime(df.date)
    tr_all = (df.dt < pd.Timestamp("2026-08-01")).to_numpy()
    te = ~tr_all
    X = feat(df)
    y_style = df.target_style.map(S2I).to_numpy()
    heroes = sorted(int(h) for h in df.target_hero.unique())
    hidx = {h: i for i, h in enumerate(heroes)}
    y_hero = df.target_hero.map(hidx).to_numpy()

    test_patches = set(df.patch[te])
    windows = {
        "all": tr_all,
        "y2026": tr_all & (df.dt >= pd.Timestamp("2026-01-01")).to_numpy(),
        "last2": tr_all & (df.dt >= pd.Timestamp("2026-04-25")).to_numpy(),
        "last1": tr_all & (df.dt >= pd.Timestamp("2026-06-17")).to_numpy(),
        "patchmatch": tr_all & df.patch.isin(test_patches).to_numpy(),
    }
    for N in (5000, 10000, 15000, 20000):
        idx = np.where(tr_all)[0]
        if len(idx) >= N:
            sel = idx[-N:]
            w = np.zeros(len(df), bool); w[sel] = True
            windows[f"recent_{N}"] = w

    results = {}
    for level, y, nc in (("style", y_style, len(STYLES)), ("hero", y_hero, len(heroes))):
        valid = ~np.isnan(y.astype(float))
        t = te & valid
        results[level] = {}
        print(f"\n[{level}] test n={t.sum()} patches={sorted(test_patches)}")
        for name, w in windows.items():
            tw = w & valid
            if tw.sum() < 100:
                continue
            r = fit_eval(X[tw], y[tw], X[t], y[t], nc)
            results[level][name] = r
            print(f"  {name:12s} n_train={r['n_train']:6d}  top1={r['top1']:.4f}  top3={r['top3']:.4f}")

    # per-league test breakdown using the all-window model
    results["per_league_test"] = {}
    for lg, grp in df[te].groupby("league_id"):
        ii = grp.index.to_numpy()
        r = fit_eval(X[tr_all], y_style[tr_all], X[ii], y_style[ii], len(STYLES))
        results["per_league_test"][str(lg)] = {"n": len(ii), "top1": r["top1"], "top3": r["top3"]}
        print(f"[per-league test {lg}] n={len(ii)} top1={r['top1']:.4f}")

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
