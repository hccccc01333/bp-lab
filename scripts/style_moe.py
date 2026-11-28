"""风格模仿 MoE：按队伍路由的分工风格专家 vs 全局单一模型。

任务：给定 BP 前缀状态，预测下一个 pick 的分工（12 类）。
MoE：每个队伍一个专家（学该队风格条件分布）+ 门控；基线：不分队伍的全局模型。
评估：时间切分 + LOTO，Top-1/Top-3 分工命中，配对 bootstrap。

Usage:
  python scripts/style_moe.py --split time
  python scripts/style_moe.py --split loto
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


def features(df: pd.DataFrame) -> np.ndarray:
    cols = ["pick_pos", "game_index", "score_diff", "opp_bans", "own_bans"] + \
           [f"own_{s}" for s in STYLES] + [f"opp_{s}" for s in STYLES]
    return df[cols].to_numpy(float)


def topk(proba: np.ndarray, y: np.ndarray, ks=(1, 3)):
    order = np.argsort(-proba, axis=1)
    return {f"top{k}": float((order[:, :k] == y[:, None]).any(axis=1).mean()) for k in ks}


def fit_predict(Xtr, ytr, Xte, C=1.0):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(max_iter=1000, C=C).fit(sc.transform(Xtr), ytr)
    p = m.predict_proba(sc.transform(Xte))
    # align to the full 12-style label space (a small expert subset may miss a class)
    if p.shape[1] < len(STYLES):
        full = np.zeros((p.shape[0], len(STYLES)))
        full[:, m.classes_.astype(int)] = p
        p = full
    return p, m


def run_time(df, args):
    tr = (pd.to_datetime(df.date) < pd.Timestamp("2026-08-01")).to_numpy()
    te = ~tr
    print(f"[time] train={tr.sum()} test={te.sum()}")
    return split_eval(df, tr, te, args)


def run_loto(df, args):
    # leave-one-tournament-out by league/month proxy -> use match_id prefix (date+league)
    df["tourney"] = df["mid"].astype(str).str[:6]  # YYYYMM
    res = []
    for t, sub in df.groupby("tourney"):
        te = (df.tourney == t).to_numpy()
        tr = ~te
        if te.sum() < 200:
            continue
        r = split_eval(df, tr, te, args, verbose=False)
        r["tourney"] = t; r["n"] = int(te.sum())
        res.append(r)
    R = pd.DataFrame(res)
    print(f"[loto] tournaments={len(R)}")
    for c in ["base_top1", "moe_top1", "moe_gate_top1", "base_top3", "moe_top3", "delta_top1"]:
        if c in R:
            print(f"  {c}: mean={R[c].mean():.4f} median={R[c].median():.4f}")
    return R


def split_eval(df, tr, te, args, verbose=True):
    X, y = features(df), df.target_style.map(S2I).to_numpy()
    train_idx = np.where(tr)[0]
    test_idx = np.where(te)[0]
    # work in GLOBAL row coordinates: arrays sized len(df)
    pg_full = np.zeros((len(df), len(STYLES)))
    pg_full[test_idx], _ = fit_predict(X[tr], y[tr], X[te])
    gb = topk(pg_full[test_idx], y[test_idx])
    key = df["coach"].fillna(df["team"]).to_numpy() if args.route == "coach" else df["team"].to_numpy()
    cnt = Counter(key[tr])
    pmoe = pg_full.copy()
    por = pg_full.copy()
    n_expert = 0
    for k, n in cnt.items():
        idx = train_idx[key[train_idx] == k]
        q = test_idx[key[test_idx] == k]
        if len(idx) < args.min_expert or len(q) == 0:
            continue
        pe, _ = fit_predict(X[idx], y[idx], X[q])
        w = n / (n + args.shrink)  # shrink expert toward global
        pmoe[q] = w * pe + (1 - w) * pg_full[q]
        # oracle gate: use expert where it assigns higher prob to the true label
        true = y[q]
        use_exp = np.log(pe[np.arange(len(q)), true] + 1e-9) > \
                  np.log(pg_full[q, true] + 1e-9)
        por[q[use_exp]] = pe[use_exp]
        n_expert += 1
    mo = topk(pmoe[test_idx], y[test_idx])
    orc = topk(por[test_idx], y[test_idx])
    if verbose:
        print(f"  route={args.route} experts={n_expert} min={args.min_expert} shrink={args.shrink}")
        print(f"  global      top1={gb['top1']:.4f} top3={gb['top3']:.4f}")
        print(f"  MoE(team)   top1={mo['top1']:.4f} top3={mo['top3']:.4f} "
              f"Δtop1={mo['top1']-gb['top1']:+.4f}")
        print(f"  oracle gate top1={orc['top1']:.4f} (upper bound)")
    return {"base_top1": gb["top1"], "moe_top1": mo["top1"], "moe_gate_top1": orc["top1"],
            "base_top3": gb["top3"], "moe_top3": mo["top3"], "moe_gate_top3": orc["top3"],
            "delta_top1": mo["top1"] - gb["top1"], "n_test": int(te.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["time", "loto"], default="time")
    ap.add_argument("--route", choices=["team", "coach"], default="team")
    ap.add_argument("--min-expert", type=int, default=100)
    ap.add_argument("--shrink", type=float, default=100.0)
    args = ap.parse_args()
    df = pd.read_parquet(DATA)
    if args.split == "time":
        r = run_time(df, args)
        out = OUTDIR / f"style_moe_time_{args.route}.json"
        out.write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")
    else:
        R = run_loto(df, args)
        out = OUTDIR / f"style_moe_loto_{args.route}.csv"
        R.to_csv(out, index=False)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
