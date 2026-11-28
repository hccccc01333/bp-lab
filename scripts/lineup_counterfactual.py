"""逐手反事实：用腾讯阵容分的蒸馏系数，比较 agent 推荐与教练实选。

方法
----
1. 用巅峰赛 5,400+ 局的腾讯阵容分（winRate[0]）拟合线性系数：
   coef[h] = 英雄 h 在蓝方时对该分的贡献（蓝方视角）。
2. 对每个 pick 决策，把"教练实选"换成"agent 推荐"，分数变化：
       蓝方行动: delta = coef[agent] - coef[coach]
       红方行动: delta = coef[coach] - coef[agent]
3. 汇总 delta 的均值与 95% CI（对决策做 bootstrap）。

重要口径
--------
这是**关联性**评分差，不是因果胜率提升；也只衡量阵容层面，
不含执行/选手状态/对手针对性。

用法:
    python scripts/lineup_counterfactual.py [--topk 1] [--raw reports/bo7_blind_ours_raw_oos.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
PEAK_REPO = Path(__import__("os").environ.get("KPL_PEAK_REPO", "peak_bp_data_local"))
LABELS = ROOT / "data/processed/lineup_winrate.jsonl"


def fit_coefs(alpha: float = 6.0):
    rows = []
    for line in LABELS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("lineup_winrate") is not None:
            rows.append(r)
    want = {r["game_key"] for r in rows}
    bp = {}
    for f in (PEAK_REPO / "games").glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                o = json.loads(line)
            except ValueError:
                continue
            k = o.get("game_key")
            if k in want and k not in bp:
                b, r_ = set(), set()
                for x in o.get("bp", []):
                    if x.get("kind") != "pick":
                        continue
                    (b if x.get("team") == "blue" else r_).add(int(x["hero_id"]))
                if len(b) == 5 and len(r_) == 5:
                    bp[k] = (sorted(b), sorted(r_))
    heroes = sorted({h for b, r in bp.values() for h in list(b) + list(r)})
    hidx = {h: i for i, h in enumerate(heroes)}
    X, y = [], []
    for r in rows:
        k = r["game_key"]
        if k not in bp:
            continue
        b, rd = bp[k]
        row = np.zeros(len(heroes))
        for h in b:
            row[hidx[h]] += 1
        for h in rd:
            row[hidx[h]] -= 1
        X.append(row)
        y.append(float(r["lineup_winrate"]))
    X, y = np.array(X), np.array(y)
    m = Ridge(alpha=alpha).fit(X, y)
    coef = {int(h): float(c) for h, c in zip(heroes, m.coef_)}
    # bootstrap 系数 SE
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(200):
        idx = rng.integers(0, len(y), len(y))
        boots.append(Ridge(alpha=alpha).fit(X[idx], y[idx]).coef_)
    se = dict(zip([int(h) for h in heroes], np.std(np.array(boots), axis=0)))
    return coef, se, len(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path,
                    default=ROOT / "reports/bo7_blind_ours_raw_oos.json")
    ap.add_argument("--topk", type=int, default=1, help="用 agent 第 K 名做对照（1=top1）")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/lineup_counterfactual.json")
    args = ap.parse_args()

    coef, se, n_peak = fit_coefs()
    h = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    name2id = {str(r.hero_name): int(r.hero_id) for r in h.itertuples()}
    id2name = {v: k for k, v in name2id.items()}
    print(f"[coef] peak n={n_peak} heroes={len(coef)}")

    data = json.loads(args.raw.read_text(encoding="utf-8"))
    deltas, skipped, rows_out = [], 0, []
    n_pick = 0
    for m in data:
        for g in m.get("games", []):
            for r in g.get("rows", []):
                if r.get("type") != "pick":
                    continue
                n_pick += 1
                side = r.get("side")
                actual = r.get("actual")
                top = r.get("top") or []
                if not top or actual is None or side not in ("blue", "red"):
                    skipped += 1
                    continue
                cand = top[min(args.topk, len(top)) - 1]
                ai, ci = name2id.get(str(cand)), name2id.get(str(actual))
                if ai is None or ci is None or ai not in coef or ci not in coef:
                    skipped += 1
                    continue
                raw = coef[ai] - coef[ci]
                d = raw if side == "blue" else -raw
                deltas.append(d)
                rows_out.append({"side": side, "coach": actual, "agent": cand, "delta": d})

    d = np.array(deltas)
    result = {"raw_file": str(args.raw.name), "topk": args.topk,
              "n_pick_decisions": n_pick, "n_used": len(d), "n_skipped": skipped}
    if len(d):
        rng = np.random.default_rng(0)
        means = [rng.choice(d, len(d), replace=True).mean() for _ in range(2000)]
        lo, hi = np.percentile(means, [2.5, 97.5])
        result.update({
            "mean_delta": float(d.mean()),
            "ci95": [float(lo), float(hi)],
            "median_delta": float(np.median(d)),
            "share_positive": float((d > 0).mean()),
            "share_zero": float((d == 0).mean()),
            "sd_delta": float(d.std()),
            "per_decision_se_typ": float(np.sqrt(2) * np.median(list(se.values()))),
        })
        print(f"[result] pick 决策 {n_pick}，可用 {len(d)}，跳过 {skipped}")
        print(f"[result] 平均 delta = {d.mean():+.3f} 分  95%CI [{lo:+.3f}, {hi:+.3f}]")
        print(f"[result] 中位 {np.median(d):+.3f}  >0 占比 {(d>0).mean():.1%}  "
              f"=0 占比 {(d==0).mean():.1%}")
        print(f"[result] 单次 delta 的系数不确定度(典型) ≈ {result['per_decision_se_typ']:.2f} 分")
    else:
        print("[result] 无可用决策")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({**result, "rows": rows_out[:500]},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
