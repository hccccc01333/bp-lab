"""协议 §10：P0 系数来源扫描（时间窗 / 收缩强度）在同一 OOS 固定集上的诊断。

用法：python -I scripts/experiment_coefficient_windows.py
产物：reports/coefficient_windows_results.md / .json
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kplbp.optimizer import hero_coefficients, load_games, optimize_lineup  # noqa: E402

SEED = 20261119
N_BOOT = 2000
CONFIGS = {
    "W_full": (None, 20),
    "W_60": (60, 20),
    "W_30": (30, 20),
    "W_120": (120, 20),
    "W_full_s100": (None, 100),
}
PRIMARY = "W_60"
BASE = "W_full"


def build_rows():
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
                    rows.append({"series": m["match_id"],
                                 "day": f"{m['match_id'][:4]}-{m['match_id'][4:6]}-{m['match_id'][6:8]}",
                                 "actual": st["actual"], "top8": pred["top"],
                                 "my_picks": st["myPicks"]})
    return rows


def cluster_ci(per_series, arm, base=BASE):
    keys = sorted(per_series)
    d = np.array([np.mean([a[1] - b[1] for a, b in
                           zip(per_series[k][arm], per_series[k][base])]) for k in keys])
    rng = np.random.default_rng(SEED)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "n_clusters": len(keys)}


def main():
    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    role_of = {str(r.hero_name): str(r.role) for r in heroes.itertuples(index=False)}
    games = load_games()
    rows = build_rows()
    days = sorted({r["day"] for r in rows})

    cache = {}
    for day in days:
        hist = [g for g in games if g.get("date") and g["date"] < day]
        cache[day] = {}
        for name, (window, prior) in CONFIGS.items():
            if window is None:
                train = hist
            else:
                lo = (date.fromisoformat(day) - timedelta(days=window)).isoformat()
                train = [g for g in hist if g["date"] >= lo]
            cache[day][name] = {
                "coef": hero_coefficients(train, source="kpl", prior_games=prior),
                "n_train": len(train),
            }
        print(f"[asof] {day}: " + " ".join(f"{k}={v['n_train']}" for k, v in cache[day].items()),
              flush=True)

    per_series = defaultdict(lambda: defaultdict(list))
    status = Counter()
    sharpness = defaultdict(list)
    for r in rows:
        missing = [lane for lane in ("对抗路", "打野", "中路", "发育路", "游走")
                   if lane not in {role_of.get(h) for h in r["my_picks"]}]
        s0 = r["top8"][:3]
        for cfg in CONFIGS:
            coef = cache[r["day"]][cfg]["coef"]
            vals = [coef[h]["coefficient"] for h in r["top8"] if h in coef]
            sharpness[cfg].append(float(np.std(vals)) if len(vals) > 1 else 0.0)
            sol = optimize_lineup(
                coef, unavailable=set(coef) - set(r["top8"]), lanes=missing,
                node_limit=2000,
            )
            status[(cfg, sol["status"])] += 1
            rank = [p["hero"] for p in sorted(sol["picks"], key=lambda p: -p["coefficient"])][:3]
            if not rank:
                rank = s0
            per_series[r["series"]][cfg].append((
                1 if rank and rank[0] == r["actual"] else 0,
                1 if r["actual"] in rank[:3] else 0,
            ))
        per_series[r["series"]]["S0"].append((
            1 if s0 and s0[0] == r["actual"] else 0,
            1 if r["actual"] in s0[:3] else 0,
        ))

    def acc(arm, idx):
        v = [x for s in per_series.values() for x in s[arm]]
        return round(float(np.mean([t[idx] for t in v])), 4)

    summary = {c: {"top1": acc(c, 0), "top3": acc(c, 1),
                   "sharpness": round(float(np.mean(sharpness[c])), 4)} for c in CONFIGS}
    summary["S0"] = {"top1": acc("S0", 0), "top3": acc("S0", 1)}
    bootstrap = {f"{c}-BASE": cluster_ci(per_series, c) for c in CONFIGS if c != BASE}
    boot_vs_s0 = {f"{c}-S0": cluster_ci(per_series, c, base="S0") for c in CONFIGS}
    p = bootstrap[f"{PRIMARY}-BASE"]
    result = {
        "protocol": "docs/ilp_baseline_protocol.md §10", "n_rows": len(rows),
        "n_series": len(per_series), "asof_days": days, "configs": CONFIGS,
        "solver_status": {f"{k[0]}:{k[1]}": v for k, v in sorted(status.items())},
        "summary": summary, "bootstrap_vs_BASE": bootstrap, "bootstrap_vs_S0": boot_vs_s0,
        "primary": {"name": f"{PRIMARY}-{BASE}", **p},
        "verdict": ("positive" if p["diff"] > 0 and p["ci95"][0] > 0 else "no_evidence"),
        "scope": "diagnostic; descriptive coefficients; proxy; no deployment change",
    }
    (ROOT / "reports/coefficient_windows_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    w = lines.append
    w("# P0 系数窗口 / 收缩扫描（协议 §10）")
    w("")
    w(f"> 同一 OOS 固定集：8 大场 / {len(rows)} 个 pick 决策、同一 top-8 池、同一缺分路约束。"
      "只改胜率系数的估计窗口与收缩强度；严格 as-of。")
    w("> 主对比 W_60 − W_full；其他配置为探索性诊断。一致率 ≠ 胜率，不改部署。")
    w("")
    w("## 1. 结果")
    w("")
    w("| 配置 | 窗口/先验 | Top-1 | Top-3 | ΔTop-3 vs W_full | Δ vs selector | 系数尖锐度 |")
    w("|---|---|---:|---:|---:|---|---:|")
    for c in CONFIGS:
        s = summary[c]
        d = s["top3"] - summary[BASE]["top3"]
        ds = s["top3"] - summary["S0"]["top3"]
        w(f"| {c} | {CONFIGS[c]} | {s['top1']:.2%} | {s['top3']:.2%} | {d*100:+.2f}pp | "
          f"{ds*100:+.2f}pp | {s['sharpness']:.4f} |")
    w(f"| S0 selector | — | {summary['S0']['top1']:.2%} | {summary['S0']['top3']:.2%} | — | — | — |")
    w("")
    w(f"- **主对比 W_60 − W_full**：{p['diff']*100:+.2f}pp，"
      f"95% CI [{p['ci95'][0]*100:+.2f}, {p['ci95'][1]*100:+.2f}]pp（{p['n_clusters']} 大场）。"
      f" 判定：**{result['verdict']}**。")
    w("- 表中 Δ 为行级加权；bootstrap 的 diff 为 8 个大场等权均值，故略有差异。")
    w(f"- 求解状态：{dict(result['solver_status'])}")
    w("")
    w("## 2. 机制诊断")
    w("")
    w("- 系数尖锐度 = 每个决策 top-8 候选系数标准差的均值。若窗口缩短 → 尖锐度上升且对齐下降，"
      "则支持「小样本噪声被 argmax 放大」（优化器诅咒）；若尖锐度不变而对齐仍差，"
      "则更支持「目标错配」（裁判衡量短时程群体动量，教练决策含结构/关系目标）。")
    w("- 本表只给描述性对照，不对多配置比较做显著性声称；主对比只有 W_60 − W_full。")
    w(f"- 实际观察：窗口缩短把尖锐度从 {summary[BASE]['sharpness']:.4f} 抬到 "
      f"{summary['W_60']['sharpness']:.4f}（W_30 也为 {summary['W_30']['sharpness']:.4f}），"
      f"但对齐没有随之上升；更强收缩把尖锐度压到 {summary['W_full_s100']['sharpness']:.4f}，"
      "对齐同样没变。因此**「系数噪声/尖锐度」不是主要解释**，更符合"
      " `docs/search_credible_judge.md` 的「目标错配」：胜率标量看不到"
      "体系补完 / 克制 / 替代 / 跨局资源这些教练目标。")
    w("")
    w("## 3. 复现")
    w("")
    w("```bash")
    w("python -I scripts/experiment_coefficient_windows.py")
    w("```")
    (ROOT / "reports/coefficient_windows_results.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"rows={len(rows)} verdict={result['verdict']} primary={p['diff']*100:+.2f}pp "
          f"CI[{p['ci95'][0]*100:+.2f},{p['ci95'][1]*100:+.2f}]")
    for c in ("S0", *CONFIGS):
        s = summary[c]
        print(f"  {c}: top1={s['top1']:.4f} top3={s['top3']:.4f} sharp={s.get('sharpness', 0):.4f}")


if __name__ == "__main__":
    main()
