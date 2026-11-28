"""版本强势英雄组合榜（巅峰赛 4,000+ 局）——作为 BP 的描述性单元。

用户意图（2026-11-20）
--------------------
不是验证"组合有独立协同信号"（那条线 peak_combo_value.md / invention_pilot.md
已否证），而是把**当前版本事实上强势的英雄搭配**做成一个榜单，供 BP 时当作
一个"打包单元"参考（例如"敖隐+少司缘"这种二连选择）。这是描述性情报，
不是"组合有魔法增益"的宣称。

方法
----
1. 数据：王者营地巅峰赛 2000-2500 分段完整 BP（私有仓库 games/*.jsonl 聚合），
   每局双方各 5 pick/ban + 胜负 + master_score + 时间。
2. 强势二人组：对每局每队的 5 个 pick 取所有 C(5,2) 组合，按 team 是否获胜累计。
   胜率做 Beta-Binomial 收缩（prior=0.5, strength k=30），只报 n>=40 的组合。
3. 基线（剥离"强者携带"偏差）：
   - 朴素基线 = 组合两成员各自边际胜率的均值 —— 但高出场组合往往是高分玩家
     在用，会系统性偏高，不能直接当协同。
   - 水平基线 = 用同 master_score 分层的期望胜率（logit 回归 win~score_diff
     的 as-of 拟合）作为该局"玩家水平"预期；净增益 = 实际胜率 - 水平基线。
   两个基线都报，让"高胜率是真是假"可判。
4. 三人组同样处理（C(5,3)），n>=25 才报。
5. 全部标注：这是**相关性/描述性**结果，不是因果；巅峰赛是排位，与 KPL 职业
   分布不同（排位 pick 率 vs KPL Spearman -0.007），迁移到 BP 需教练判断。

用法
----
    python scripts/peak_strong_combos.py \
        --bp data/processed/peak_bp_fresh.parquet \
        --out reports/peak_strong_combos.json
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
SHRINK_K = 30.0
MIN_N_PAIR = 40
MIN_N_TRIO = 25


def load_names() -> dict[int, str]:
    p = ROOT / "data/processed/heroes.parquet"
    if p.exists():
        h = pd.read_parquet(p)
        if {"hero_id", "hero_name"}.issubset(h.columns):
            return {int(r.hero_id): str(r.hero_name) for r in h.itertuples()}
    return {}


def fit_strength_baseline(games: list[dict]) -> LogisticRegression:
    """win ~ (blue_mean_score - red_mean_score)，剥离玩家水平。"""
    X = np.array([[g["blue_score"] - g["red_score"]] for g in games])
    y = np.array([g["blue_win"] for g in games])
    if len(np.unique(y)) < 2:
        return None
    m = LogisticRegression(C=1e3, solver="liblinear")
    m.fit(X, y)
    return m


def build_games(df: pd.DataFrame) -> list[dict]:
    games = []
    p = df[df.kind == "pick"]
    for _, g in p.groupby("game_key"):
        b = sorted(set(int(x) for x in g[g.team == "blue"].hero_id))
        r = sorted(set(int(x) for x in g[g.team == "red"].hero_id))
        y = g.target_won.iloc[0]
        try:
            y = int(float(y))
        except (TypeError, ValueError):
            continue
        bs = float(g[g.team == "blue"].master_score.mean())
        rs = float(g[g.team == "red"].master_score.mean())
        if len(b) != 5 or len(r) != 5 or (set(b) & set(r)):
            continue
        games.append({"blue": b, "red": r, "blue_win": y,
                      "blue_score": bs, "red_score": rs,
                      "date": str(g.date.iloc[0])})
    return games


def rank_combos(games: list[dict], size: int, min_n: int,
                model: LogisticRegression, hero_wr: dict[int, float],
                names: dict[int, str]) -> list[dict]:
    agg = defaultdict(lambda: [0.0, 0, 0.0])  # key -> [wins, n, sum_expected]
    for g in games:
        exp_blue = float(model.predict_proba([[g["blue_score"] - g["red_score"]]])[0, 1])
        for team, win, exp in ((g["blue"], g["blue_win"], exp_blue),
                               (g["red"], 1 - g["blue_win"], 1 - exp_blue)):
            for combo in itertools.combinations(team, size):
                rec = agg[combo]
                rec[0] += win
                rec[1] += 1
                rec[2] += exp
    out = []
    for key, (wins, n, exps) in agg.items():
        if n < min_n:
            continue
        shrunk = (wins + SHRINK_K * 0.5) / (n + SHRINK_K)
        naive = sum(hero_wr.get(h, 0.5) for h in key) / size
        baseline = exps / n
        out.append({
            "heroes": [int(h) for h in key],
            "names": [names.get(int(h), str(h)) for h in key],
            "n": n,
            "win_rate": round(wins / n, 4),
            "shrunk_win_rate": round(shrunk, 4),
            "naive_hero_baseline": round(naive, 4),
            "level_baseline": round(baseline, 4),
            "lift_vs_naive": round(wins / n - naive, 4),
            "lift_vs_level": round(wins / n - baseline, 4),
        })
    out.sort(key=lambda x: -x["shrunk_win_rate"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bp", type=Path, default=ROOT / "data/processed/peak_bp_fresh.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/peak_strong_combos.json")
    args = ap.parse_args()

    df = pd.read_parquet(args.bp)
    games = build_games(df)
    print(f"[data] {len(games)} strict 5v5 games; "
          f"{df.date.min()} .. {df.date.max()}")

    names = load_names()
    model = fit_strength_baseline(games)

    # per-hero marginal win rate (for naive baseline)
    hw = defaultdict(lambda: [0.0, 0])
    for g in games:
        for team, win in ((g["blue"], g["blue_win"]), (g["red"], 1 - g["blue_win"])):
            for h in team:
                hw[h][0] += win
                hw[h][1] += 1
    hero_wr = {h: w / n for h, (w, n) in hw.items()}

    pairs = rank_combos(games, 2, MIN_N_PAIR, model, hero_wr, names)
    trios = rank_combos(games, 3, MIN_N_TRIO, model, hero_wr, names)

    report = {
        "source": "王者营地巅峰赛 2000-2500, private repo games/*.jsonl (aggregated)",
        "n_games": len(games),
        "date_range": [str(df.date.min()), str(df.date.max())],
        "method": {
            "shrink_k": SHRINK_K,
            "min_n_pair": MIN_N_PAIR,
            "min_n_trio": MIN_N_TRIO,
            "level_baseline": "logistic win ~ (blue_mean_score - red_mean_score)",
        },
        "level_model_coef": (round(float(model.coef_[0, 0]), 4) if model is not None else None),
        "n_pairs_reported": len(pairs),
        "n_trios_reported": len(trios),
        "top_pairs": pairs[:40],
        "top_trios": trios[:30],
        "caveat": (
            "描述性/相关性强势组合榜，不是因果或协同证明。朴素基线含"
            "强者携带偏差（高分局玩家水平高），剥离水平的 lift_vs_level 才是"
            "净增益估计；巅峰赛是排位，与 KPL 职业分布不同，迁移需教练判断。"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[top pairs]")
    for r in pairs[:12]:
        print(f"  {'+'.join(r['names']):24s} n={r['n']:4d} wr={r['win_rate']:.3f} "
              f"lift_level={r['lift_vs_level']:+.3f}")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
