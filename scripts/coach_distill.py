"""教练蒸馏：为每个教练训练独立的模仿专家，报告各教练自己的 TOP 指标。

与 style_moe 的关键区别：
  - style_moe 用动态门控（从状态猜该用哪个专家）—— 门控学不出来 (AUC 0.53)
  - 这里教练身份在赛前已知，直接静态分组，无需门控
  - 目标不是"整体 MoE 超过全局"，而是诊断"哪些教练可蒸馏、TOP 指标多少"

设计：
  时间切分 train<2026-08 / test>=2026-08（贴近部署：预测未来）
  对每个教练 c:
    - expert_c: 只用 c 的 train 决策训练
    - global: 用全部 train 决策训练
    在 c 的 test 决策上分别评 Top-1/Top-3，配对 bootstrap CI
  另做 LOTO（按 league_id）覆盖更多教练。

Usage:
  python scripts/coach_distill.py --level style --split time
  python scripts/coach_distill.py --level style --split loto
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/style_moe_decisions.parquet"
OUTDIR = ROOT / "reports"
STYLES = sorted(["战边", "坦边", "刺野", "战野", "坦野", "法核", "工具人",
                 "呆射", "游射", "开团辅", "保护辅", "功能辅"])
S2I = {s: i for i, s in enumerate(STYLES)}
STYLE_COLS = [f"own_{s}" for s in STYLES] + [f"opp_{s}" for s in STYLES]


def feat(df):
    base = ["pick_pos", "game_index", "score_diff", "opp_bans", "own_bans"] + STYLE_COLS
    return df[base].to_numpy(float)


def fit_proba(Xtr, ytr, Xte, n_class):
    if len(np.unique(ytr)) < 2:
        return None
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(max_iter=1000, C=1.0).fit(sc.transform(Xtr), ytr)
    p = m.predict_proba(sc.transform(Xte))
    if p.shape[1] < n_class:
        full = np.zeros((p.shape[0], n_class))
        full[:, m.classes_.astype(int)] = p
        p = full
    return p


def topk(p, y, ks=(1, 3)):
    if p is None:
        return {f"top{k}": float("nan") for k in ks}
    order = np.argsort(-p, axis=1)
    return {f"top{k}": float((order[:, :k] == y[:, None]).any(1).mean()) for k in ks}


def boost_ci(hit_a, hit_b, mids, n=400):
    """cluster bootstrap CI for mean(a-b) by match_id"""
    um = np.unique(mids)
    idx = {m: np.where(mids == m)[0] for m in um}
    rng = np.random.default_rng(11)
    d = []
    for _ in range(n):
        ii = np.concatenate([idx[m] for m in rng.choice(um, len(um), replace=True)])
        d.append(hit_a[ii].mean() - hit_b[ii].mean())
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


def evaluate_coach(df, tr, te, coach, level):
    X = feat(df)
    if level == "style":
        y = df.target_style.map(S2I).to_numpy()
        n_class = len(STYLES)
    else:
        heroes = sorted(int(h) for h in df.target_hero.unique())
        hidx = {h: i for i, h in enumerate(heroes)}
        y = df.target_hero.map(hidx).to_numpy()
        n_class = len(heroes)
    valid = ~np.isnan(y.astype(float))
    tr = tr & valid; te = te & valid
    ci = np.where(te)[0]
    ct = df.coach.to_numpy()
    # which coaches have enough data both sides
    cands = {c for c in (set(ct[tr]) & set(ct[te])) if isinstance(c, str)}
    rows = []
    # global expert trained on all train
    pg = fit_proba(X[tr], y[tr].astype(int), X[ci], n_class)
    for c in sorted(cands):
        ex = np.where(tr & (ct == c))[0]
        q = ci[ct[ci] == c]
        if len(ex) < 80 or len(q) < 30:
            continue
        pe = fit_proba(X[ex], y[ex].astype(int), X[q], n_class)
        if pe is None or pg is None:
            continue
        ye = y[q].astype(int)
        # per-coach global proba (slice of the global fit)
        # recompute global on this subset to avoid indexing mismatch
        pg_c = fit_proba(X[tr], y[tr].astype(int), X[q], n_class)
        ge, ee = topk(pg_c, ye), topk(pe, ye)
        og = np.argsort(-pg_c, axis=1); oe = np.argsort(-pe, axis=1)
        g1 = (og[:, :1] == ye[:, None]).any(1).astype(int)
        e1 = (oe[:, :1] == ye[:, None]).any(1).astype(int)
        g3 = (og[:, :3] == ye[:, None]).any(1).astype(int)
        e3 = (oe[:, :3] == ye[:, None]).any(1).astype(int)
        mids = df.iloc[q].mid.to_numpy()
        rows.append({"coach": c, "n_train": len(ex), "n_test": len(q),
                     "global_top1": ge["top1"], "expert_top1": ee["top1"],
                     "global_top3": ge["top3"], "expert_top3": ee["top3"],
                     "delta_top1": ee["top1"] - ge["top1"],
                     "delta_top3": ee["top3"] - ge["top3"],
                     "ci_top1": boost_ci(e1, g1, mids),
                     "ci_top3": boost_ci(e3, g3, mids)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["style", "hero"], default="style")
    ap.add_argument("--split", choices=["time", "loto"], default="time")
    args = ap.parse_args()
    df = pd.read_parquet(DATA)
    if args.split == "time":
        tr = (pd.to_datetime(df.date) < pd.Timestamp("2026-08-01")).to_numpy()
        R = evaluate_coach(df, tr, ~tr, "x", args.level)
    else:
        R = []
        for lg in df.league_id.unique():
            te = (df.league_id == lg).to_numpy()
            if te.sum() < 300:
                continue
            R += evaluate_coach(df, ~te, te, "x", args.level)
            # note: duplicates possible; aggregate below
    E = pd.DataFrame(R)
    if args.split == "loto" and len(E):
        num = [c for c in E.columns if c != "coach" and c not in ("ci_top1", "ci_top3")]
        E = E.groupby("coach")[num].mean().reset_index()
        # CI not meaningful after averaging folds; drop
        E["ci_top1"] = [[float("nan"), float("nan")]] * len(E)
        E["ci_top3"] = [[float("nan"), float("nan")]] * len(E)
    out = OUTDIR / f"coach_distill_{args.level}_{args.split}.json"
    if len(E):
        print(f"[distill {args.level}/{args.split}] coaches={len(E)}")
        for r in E.sort_values("delta_top1", ascending=False).itertuples():
            sig = "" if r.ci_top1[0] > 0 else (" *" if r.ci_top1[1] < 0 else "")
            print(f"  {r.coach:12s} n={r.n_train:5.0f}/{r.n_test:4.0f} "
                  f"global1={r.global_top1:.3f} expert1={r.expert_top1:.3f} "
                  f"Δ1={r.delta_top1:+.3f} CI={[round(x,3) for x in r.ci_top1]}{sig}")
        print(f"  mean Δtop1={E.delta_top1.mean():+.4f}; "
              f"coaches expert>global={(E.delta_top1>0).sum()}/{len(E)}; "
              f"significant positive={(E.ci_top1.map(lambda x:x[0]>0)).sum()}")
        out.write_text(json.dumps({"rows": E.to_dict("records"),
                                   "mean_delta_top1": float(E.delta_top1.mean()),
                                   "n_positive": int((E.delta_top1>0).sum()),
                                   "n_sig_positive": int(E.ci_top1.map(lambda x:x[0]>0).sum()),
                                   "n": len(E)}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
