"""预注册实验：ILP 结构性基线 vs selector（固定 OOS BO7 pick 集）。

协议见 docs/ilp_baseline_protocol.md（先于本脚本写定）。
用法：python -I scripts/experiment_ilp_baseline.py
产物：reports/ilp_baseline_results.md / .json
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parents[1]
ROLES = ("对抗路", "打野", "中路", "发育路", "游走")
CORE_CAPS = ("前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动")
SEED = 20261119
N_BOOT = 2000


def load_assets():
    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    role_of = {str(r.hero_name): str(r.role) for r in heroes.itertuples(index=False)}

    cap_df = pd.read_csv(ROOT / "data/kb/hero_capabilities_133.csv")
    name_to_id = {str(r.hero_name): int(r.hero_id) for r in heroes.itertuples(index=False)}
    caps_raw = {
        int(r.hero_id): np.array([float(r[c]) for c in CORE_CAPS], dtype=float)
        for _, r in cap_df.iterrows()
    }
    caps = {nm: float(np.count_nonzero(caps_raw.get(hid, np.zeros(len(CORE_CAPS))) > 0)) / len(CORE_CAPS)
            for nm, hid in name_to_id.items()}

    meta = np.load(ROOT / "data/processed/91m/meta_prior.npz")
    dates = [str(x)[:10] for x in meta["dates"]]
    meta_ids = {int(h): i for i, h in enumerate(meta["hero_ids"])}
    matrix = np.asarray(meta["prior"], dtype=float)
    cache: dict[str, dict[str, float]] = {}

    def coef_for(names: list[str], day: str) -> dict[str, float]:
        # 协议 §8：按比赛日 as-of，禁止未来日期
        if day not in cache:
            idx = max(0, int(np.searchsorted(np.asarray(dates), day)) - 1)
            row = matrix[idx]
            pmax = float(row.max()) or 1.0
            cache[day] = {nm: 0.7 * (row[meta_ids[hid]] / pmax if hid in meta_ids else 0.0)
                          + 0.3 * caps.get(nm, 0.0) for nm, hid in name_to_id.items()}
        return cache[day]

    return role_of, coef_for


def build_rows():
    states = json.loads((ROOT / "reports/bo7_blind_states_oos.json").read_text(encoding="utf-8"))
    raw = json.loads((ROOT / "reports/bo7_blind_ours_raw_oos.json").read_text(encoding="utf-8"))
    raw_map = {(m["match_id"], g["game"]): g["rows"] for m in raw for g in m["games"]}
    rows = []
    for m in states:
        for g in m["games"]:
            if g["game"] == 7:  # 盲选排除（协议 §2）
                continue
            rs = raw_map[(m["match_id"], g["game"])]
            for st, pred in zip(g["rows"], rs):
                if st["type"] != "pick" or st.get("_blind") or st["step"] != pred["step"]:
                    continue
                rows.append({
                    "series": m["match_id"], "game": g["game"], "step": st["step"],
                    "actual": st["actual"], "top8": pred["top"],
                    "my_picks": st["myPicks"],
                    "available": [x["name"] for x in st["availableHeroes"]],
                })
    return rows


def solve_lineup(cands: list[str], missing: list[str], role_of: dict, c: np.ndarray):
    """返回 (选中英雄列表, 是否可行)。"""
    n = len(cands)
    if n == 0:
        return [], False
    A, b = [], []
    for r in missing:
        idx = [i for i, h in enumerate(cands) if role_of.get(h) == r]
        if not idx:
            return [], False
        row = np.zeros(n)
        row[idx] = 1.0
        A.append(row)
        b.append(1.0)
    if not A:
        return [], True
    A = np.array(A)
    cons = LinearConstraint(A, np.array(b), np.array(b))
    res = milp(c=-c, integrality=np.ones(n), bounds=Bounds(0, 1), constraints=cons,
               options={"time_limit": 10})
    if not res.success:
        return [], False
    return [cands[i] for i, v in enumerate(res.x) if v > 0.5], True


def rank_from_plan(plan: list[str], pool: list[str], coef: dict, k: int = 3) -> list[str]:
    picked = sorted(plan, key=lambda h: -coef.get(h, 0.0))
    rest = sorted((h for h in pool if h not in plan), key=lambda h: -coef.get(h, 0.0))
    return (picked + rest)[:k]


def acc(vals: list[tuple[int, int]]) -> dict:
    n = len(vals)
    t1 = sum(a for a, _ in vals) / n
    t3 = sum(b for _, b in vals) / n
    return {"n": n, "top1": round(t1, 4), "top3": round(t3, 4)}


def cluster_ci(per_series: dict[str, list[tuple[int, int]]], arm: str, idx: int, base: str = "S0"):
    keys = sorted(per_series)
    d = np.array([np.mean([a[idx] - b[idx] for a, b in
                           zip(per_series[k][arm], per_series[k][base])])
                  for k in keys])
    rng = np.random.default_rng(SEED)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "n_clusters": len(keys), "unit": "series cluster bootstrap"}


def main() -> None:
    role_of, coef_for = load_assets()
    rows = build_rows()
    per_series = defaultdict(lambda: defaultdict(list))
    n_infeas_i1 = n_infeas_i2 = 0
    changed = 0
    asof_days: set[str] = set()

    for r in rows:
        sid = r["series"]
        day = f"{sid[:4]}-{sid[4:6]}-{sid[6:8]}"
        asof_days.add(day)
        coef = coef_for([], day)  # 协议 §8：按比赛日 as-of
        missing = [x for x in ROLES if x not in {role_of.get(h) for h in r["my_picks"]}]
        avail = [h for h in r["available"] if h in role_of and role_of[h] in ROLES]
        top8 = [h for h in r["top8"] if h in role_of]

        # S0 / S1
        ranks = {"S0": top8[:3],
                 "S1": [h for h in top8 if role_of.get(h) in missing][:3]}

        # I1：同池（top8）；不可行则回退 S0（协议 §4）
        pool1 = [h for h in top8 if h in avail and role_of.get(h) in missing]
        plan1, ok1 = solve_lineup(pool1, missing, role_of, np.array([coef.get(h, 0.0) for h in pool1]))
        if ok1:
            ranks["I1"] = rank_from_plan(plan1, pool1, coef)
            if ranks["I1"][:1] != ranks["S0"][:1]:
                changed += 1
        else:
            ranks["I1"] = ranks["S0"]
            n_infeas_i1 += 1

        # I2：全池（诊断，非公平对比）
        pool2 = [h for h in avail if role_of.get(h) in missing]
        plan2, ok2 = solve_lineup(pool2, missing, role_of, np.array([coef.get(h, 0.0) for h in pool2]))
        if ok2:
            ranks["I2"] = rank_from_plan(plan2, pool2, coef)
        else:
            ranks["I2"] = ranks["S0"]
            n_infeas_i2 += 1

        for arm, rk in ranks.items():
            hit1 = 1 if rk and rk[0] == r["actual"] else 0
            hit3 = 1 if r["actual"] in rk[:3] else 0
            per_series[r["series"]][arm].append((hit1, hit3))

    arms = ["S0", "S1", "I1", "I2"]
    summary = {a: acc([v for s in per_series.values() for v in s[a]]) for a in arms}
    summary["I1"]["change_rate"] = round(changed / len(rows), 4)
    summary["I1"]["infeasible_rate"] = round(n_infeas_i1 / len(rows), 4)
    summary["I2"]["infeasible_rate"] = round(n_infeas_i2 / len(rows), 4)
    bootstrap = {
        f"{a}-S0_top3": cluster_ci(per_series, a, 1)
        for a in ("S1", "I1", "I2")
    }
    bootstrap["I1-S0_top1"] = cluster_ci(per_series, "I1", 0)

    per_series_delta = {
        s: round(float(np.mean([v[1] - s0[1] for v, s0 in zip(per_series[s]["I1"], per_series[s]["S0"])])), 4)
        for s in sorted(per_series)
    }

    result = {
        "protocol": "docs/ilp_baseline_protocol.md", "seed": SEED, "n_boot": N_BOOT,
        "meta_asof_days": sorted(asof_days), "n_rows": len(rows), "n_series": len(per_series),
        "summary": summary, "bootstrap": bootstrap, "per_series_i1_minus_s0_top3": per_series_delta,
        "verdict": ("positive" if bootstrap["I1-S0_top3"]["diff"] > 0 and
                    bootstrap["I1-S0_top3"]["ci95"][0] > 0 else "no_evidence"),
        "scope": "proxy objective; pick rows only; no deployment change; experiment A NO-GO stands",
    }
    (ROOT / "reports/ilp_baseline_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    w = lines.append
    w("# ILP 结构性基线 vs selector — 预注册实验结果")
    w("")
    w(f"> 协议：[ilp_baseline_protocol.md](../docs/ilp_baseline_protocol.md)（先于结果写定）。"
      f"固定 OOS 集：8 大场 / {len(rows)} 个 pick 决策，meta 按比赛日 as-of"
      f"（{min(asof_days)} ~ {max(asof_days)}，协议 §8）。")
    w("> 代理目标诊断：一致率 ≠ 胜率；不改部署，实验 A NO-GO 不受影响。")
    w("")
    w("## 1. 主结果")
    w("")
    w("| 臂 | 候选池 | Top-1 | Top-3 | ΔTop-3 vs S0 |")
    w("|---|---|---:|---:|---:|")
    for a, label in (("S0", "selector（部署 v29np）"), ("S1", "selector + 分路过滤"),
                     ("I1", "ILP 同池（主）"), ("I2", "ILP 全池（诊断）")):
        s = summary[a]
        d = s["top3"] - summary["S0"]["top3"]
        w(f"| {a} {label} | {'top-8' if a != 'I2' else '全部可用'} | "
          f"{s['top1']:.2%} | {s['top3']:.2%} | {d*100:+.2f}pp |")
    w("")
    v = bootstrap["I1-S0_top3"]
    w(f"- **主对比 I1 − S0（Top-3）**：{v['diff']*100:+.2f}pp，"
      f"大场 cluster bootstrap 95% CI [{v['ci95'][0]*100:+.2f}, {v['ci95'][1]*100:+.2f}]pp"
      f"（{v['n_clusters']} 个 cluster）。")
    w(f"- I1 相对 S0 改动率 {summary['I1']['change_rate']:.1%}；同池不可行率 "
      f"{summary['I1']['infeasible_rate']:.1%}（回退 S0）；全池不可行率 {summary['I2']['infeasible_rate']:.1%}。")
    w(f"- 判定：**{result['verdict']}**（协议 §5：Δ>0 且 CI 下界>0 才算正向证据）。")
    w("- 注：表中 Δ 是行级加权差，bootstrap 的 diff 是 8 个大场等权均值，故两者略有差异。")
    w("")
    w("## 2. 逐大场 Δ（I1 − S0，Top-3）")
    w("")
    w("| 大场 | Δ |")
    w("|---|---:|")
    for s, d in per_series_delta.items():
        w(f"| {s} | {d*100:+.2f}pp |")
    w("")
    w("## 3. 次级 bootstrap")
    w("")
    w("| 对比 | Δ | 95% CI |")
    w("|---|---:|---|")
    for k, b in bootstrap.items():
        w(f"| {k} | {b['diff']*100:+.2f}pp | [{b['ci95'][0]*100:+.2f}, {b['ci95'][1]*100:+.2f}]pp |")
    w("")
    w("## 4. 解读与边界")
    w("")
    w("- I1 与 S0 用**同一个 top-8 候选池**，差别只在排序规则：这隔离了「结构约束 + 规则分」的净效果。")
    w("- I2 用全部可用英雄，池更大，不是公平对比；它只回答「如果候选池不受 selector 限制，ILP 的天花板在哪」。")
    w("- 系数是规则分而非可信价值（实验 A：ΔR²=−0.0026，NO-GO）；即使 I1 胜出也只能称代理目标收益。")
    w("- 只评 pick 行、静态一次性优化；ban 的拆组合/封克制与对手后续反应都不在模型内。")
    w("- 8 个大场 cluster 的 CI 本来就宽；「未观察到增益」不等于「证明无效」。")
    w("")
    w("## 5. 复现")
    w("")
    w("```bash")
    w("python -I scripts/experiment_ilp_baseline.py")
    w("```")
    (ROOT / "reports/ilp_baseline_results.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"rows={len(rows)} series={len(per_series)} verdict={result['verdict']}")
    for a in arms:
        s = summary[a]
        print(f"  {a}: top1={s['top1']:.4f} top3={s['top3']:.4f}")
    print(f"  I1-S0 top3 {v['diff']*100:+.2f}pp CI[{v['ci95'][0]*100:+.2f},{v['ci95'][1]*100:+.2f}]")


if __name__ == "__main__":
    main()
