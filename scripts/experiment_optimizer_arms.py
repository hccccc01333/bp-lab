"""协议 §9 追加臂：把用户本地的 P0/P1/P2 优化器原型接到同一 OOS 固定集。

协议见 docs/ilp_baseline_protocol.md §9。
用法：python -I scripts/experiment_optimizer_arms.py [--limit N]
产物：reports/optimizer_arms_results.md / .json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kplbp.optimizer import (counter_signals, hero_coefficients, load_games,  # noqa: E402
                             optimize_lineup, opponent_scenarios, pair_synergies)

SEED = 20261119
N_BOOT = 2000
ARMS = ("O0", "O1", "O2")


def build_rows() -> list[dict]:
    states = json.loads((ROOT / "reports/bo7_blind_states_oos.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "reports/bo7_blind_ours_raw_oos.json").read_text(encoding="utf-8"))
    raw_map = {(m["match_id"], g["game"]): g["rows"] for m in raw for g in m["games"]}
    rows = []
    for m in states:
        for g in m["games"]:
            if g["game"] == 7:
                continue
            for st, pred in zip(g["rows"], raw_map[(m["match_id"], g["game"])]):
                if st["type"] == "pick" and not st.get("_blind") and st["step"] == pred["step"]:
                    rows.append({"series": m["match_id"], "day": f"{m['match_id'][:4]}-{m['match_id'][4:6]}-{m['match_id'][6:8]}",
                                 "actual": st["actual"], "top8": pred["top"],
                                 "my_picks": st["myPicks"]})
    return rows


def cluster_ci(per_series, arm, base="S0"):
    keys = sorted(per_series)
    d = np.array([np.mean([a[1] - b[1] for a, b in
                           zip(per_series[k][arm], per_series[k][base])]) for k in keys])
    rng = np.random.default_rng(SEED)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "n_clusters": len(keys)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    role_of = {str(r.hero_name): str(r.role) for r in heroes.itertuples(index=False)}

    games = load_games()
    rows = build_rows()
    if a.limit:
        rows = rows[:a.limit]
    days = sorted({r["day"] for r in rows})

    cache = {}
    for day in days:
        train = [g for g in games if g.get("date") and g["date"] < day]
        coef = hero_coefficients(train, source="kpl")  # 默认 0.5 caps + 0.5 shrunk win, prior20
        cache[day] = {
            "coef": coef,
            "syn": pair_synergies(train, coef, source="kpl", min_games=30,
                                  max_pairs=20, prior_games=8, synergy_weight=1.0),
            "cnt": counter_signals(train, coef, source="kpl", min_games=30,
                                   max_pairs=20, prior_games=8, counter_weight=1.0),
            "scn": opponent_scenarios(train, source="kpl", max_scenarios=10, min_games=3),
        }
        print(f"[asof] {day}: train_games={len(train)} syn={len(cache[day]['syn'])} "
              f"cnt={len(cache[day]['cnt'])} scn={len(cache[day]['scn'])}", flush=True)

    per_series = defaultdict(lambda: defaultdict(list))
    status = Counter()
    changed = Counter()
    for r in rows:
        top8 = r["top8"][:3]
        missing = [lane for lane in ("对抗路", "打野", "中路", "发育路", "游走")
                   if lane not in {role_of.get(h) for h in r["my_picks"]}]
        scores = {"S0": top8}
        for arm in ARMS:
            b = cache[r["day"]]
            coef = b["coef"]
            # 与 S0/I1 同池同缺分路：只允许 selector top-8 进入求解
            unavailable = set(coef) - set(r["top8"])
            sol = optimize_lineup(
                coef, unavailable=unavailable, lanes=missing,
                synergies=b["syn"] if arm == "O1" else {},
                counters=b["cnt"] if arm == "O2" else {},
                scenarios=b["scn"] if arm == "O2" else [],
                node_limit=2000,
            )
            status[(arm, sol["status"])] += 1
            picks = sol["picks"]
            rank = [p["hero"] for p in sorted(picks, key=lambda p: -p["coefficient"])]
            if not rank:
                rank = top8
            else:
                changed[arm] += int(rank[:1] != top8[:1])
            scores[arm] = rank[:3]

        for arm, rk in scores.items():
            per_series[r["series"]][arm].append((
                1 if rk and rk[0] == r["actual"] else 0,
                1 if r["actual"] in rk[:3] else 0,
            ))

    def acc(arm, idx):
        v = [x for s in per_series.values() for x in s[arm]]
        return round(float(np.mean([t[idx] for t in v])), 4)

    summary = {arm: {"top1": acc(arm, 0), "top3": acc(arm, 1),
                     "change_rate": round(changed[arm] / len(rows), 4)} for arm in ARMS}
    summary["S0"] = {"top1": acc("S0", 0), "top3": acc("S0", 1)}
    bootstrap = {f"{arm}-S0_top3": cluster_ci(per_series, arm) for arm in ARMS}
    result = {
        "protocol": "docs/ilp_baseline_protocol.md §9", "n_rows": len(rows),
        "n_series": len(per_series), "asof_days": days,
        "params": {"prior_games": 20, "min_pair_games": 30, "max_pairs": 20,
                   "max_counter_pairs": 20, "max_scenarios": 10, "node_limit": 2000},
        "solver_status": {f"{k[0]}:{k[1]}": v for k, v in sorted(status.items())},
        "summary": summary, "bootstrap": bootstrap,
        "verdict": ("positive" if all(bootstrap[f"{x}-S0_top3"]["diff"] > 0 and
                                     bootstrap[f"{x}-S0_top3"]["ci95"][0] > 0 for x in ARMS)
                    else "no_evidence"),
        "scope": "proxy; same top-8 pool; descriptive coefficients; no deployment change",
    }
    (ROOT / "reports/optimizer_arms_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    w = lines.append
    w("# 用户本地优化器原型（P0/P1/P2）接入 OOS 固定集")
    w("")
    w("> 协议 [ilp_baseline_protocol.md](../docs/ilp_baseline_protocol.md) §9（结果未运行前写定）。"
      f"同一 440 行 pick 集、同一 selector top-8 候选池；系数按比赛日 as-of 只用历史比赛。")
    w("> 描述性统计系数，非因果强度；P2 非完整博弈树；代理目标诊断，不改部署。")
    w("")
    w("## 1. 结果")
    w("")
    w("| 臂 | 模型 | Top-1 | Top-3 | ΔTop-3 vs S0 | 95% CI | 相对 S0 改动率 |")
    w("|---|---|---:|---:|---:|---|---:|")
    for arm, label in (("S0", "selector v29np"), ("O0", "P0 线性"),
                       ("O1", "P1 + 配合"), ("O2", "P2 + 克制 + 鲁棒")):
        s = summary[arm]
        d = s["top3"] - summary["S0"]["top3"]
        b = bootstrap.get(f"{arm}-S0_top3")
        ci = "—" if not b else f"[{b['ci95'][0]*100:+.2f}, {b['ci95'][1]*100:+.2f}]pp"
        rate = f"{s['change_rate']:.1%}" if "change_rate" in s else "—"
        w(f"| {arm} | {label} | {s['top1']:.2%} | {s['top3']:.2%} | {d*100:+.2f}pp | {ci} | {rate} |")
    w("")
    w(f"- 求解状态：{dict(result['solver_status'])}")
    w(f"- 判定：**{result['verdict']}**（§9：Δ>0 且 CI 下界>0 才算正向证据）。")
    w("")
    w("## 2. 与既有结论的关系")
    w("")
    w("- `docs/OPTIMIZER.md` 已记录 P1 的 LP 松弛出现分数解（上界 1.9295 vs 整数最优 1.8121），"
      "P2 时间外检验增益 −1.1pp、`generalizes=false`。")
    w("- 本实验在**同一固定集**上复核：P0/P1/P2 与 selector 共用 8 人候选池，只换系数与约束结构，"
      "因此差异可归因于「优化目标」本身。")
    w("- 结论边界：Top-3 一致率不是胜率；「未观察到增益」不等于「证明无效」。")
    w("")
    w("## 3. 复现")
    w("")
    w("```bash")
    w("python -I scripts/experiment_optimizer_arms.py")
    w("```")
    (ROOT / "reports/optimizer_arms_results.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"rows={len(rows)} verdict={result['verdict']}")
    for arm in ("S0", *ARMS):
        s = summary[arm]
        print(f"  {arm}: top1={s['top1']:.4f} top3={s['top3']:.4f} change={s.get('change_rate', 0):.3f}")
    print("status:", dict(result["solver_status"]))


if __name__ == "__main__":
    main()
