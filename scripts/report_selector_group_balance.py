"""Render reports/selector_group_balance_results.json into Markdown.

Usage:
    .venv_llm\\Scripts\\python.exe -I scripts/report_selector_group_balance.py \
        reports/selector_group_balance_results.json \
        --out reports/selector_group_balance_results.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def pct(x, nd=2):
    return "—" if x is None else f"{100.0 * float(x):.{nd}f}"


def ci(d):
    if not d:
        return "—"
    return (f"{100.0 * d['delta']:+.2f}pp "
            f"[{100.0 * d['ci95'][0]:+.2f}, {100.0 * d['ci95'][1]:+.2f}] "
            f"({d['sign_positive']}/{d['folds']})")


def mean_at(seeds: dict, field: str):
    vals = [v[field] for v in seeds.values() if v.get(field) is not None]
    return sum(vals) / len(vals) if vals else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("json", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports/selector_group_balance_results.md"))
    args = ap.parse_args()
    r = json.loads(args.json.read_text(encoding="utf-8"))

    lines = [
        "# Selector 架构上的 GroupBalance 复核：结果报告",
        "",
        "> 预注册：[docs/selector_group_balance_protocol.md](../docs/selector_group_balance_protocol.md)；"
        f"生成于 {r.get('created', '?')}；耗时 {r.get('elapsed_sec', '?')}s。",
        "",
        "**预注册规则**：GroupBalance − ERM 的最差赛事段 Top-3 在 ≥4/5 个滚动切点为正，"
        "且按切点聚类的 bootstrap 95% CI 下界 > 0，并且总体 Top-3 下降不超过 1pp。"
        "指标是教练动作在候选池内的 Top-3 一致率，不是胜率；绝对 Top-3 因池子 as-of 泄漏"
        "只作背景，不参与判定。",
        "",
        "## 1. 配置",
        "",
        "| 项 | 值 |",
        "|---|---|",
    ]
    cfg = r.get("config", {})
    for k in ("protocol", "seeds", "arms", "phases", "steps", "val_every",
              "patience", "batch_size", "lr", "wd"):
        if k in cfg:
            lines.append(f"| {k} | `{cfg[k]}` |")
    lines += ["", f"- 决策数 {r['data']['n_decisions']:,}；剔除缓存中非白名单决策 "
                  f"{r['data']['n_dropped']} 条。", ""]

    sec = 2
    for protocol in ("R", "F"):
        folds = r.get("folds", {}).get(protocol, {})
        if not folds:
            continue
        title = "主协议 R：滚动起点 + 累积测试" if protocol == "R" else "副协议 F：赛事前向链"
        lines += ["", f"## {sec}. {title}", "",
                  "| 折 | n_train | n_test | 测试组 | 相位 | 臂 | overall Top-3 | worst-group Top-3 |",
                  "|---|---:|---:|---|---|---|---:|---:|"]
        for name, f in folds.items():
            for phase in ("ban", "pick"):
                p = f.get("phases", {}).get(phase, {})
                for arm in ("ERM", "GroupBalance"):
                    a = p.get(arm)
                    if not a:
                        continue
                    ov = mean_at(a["seeds"], "overall")
                    wo = mean_at(a["seeds"], "worst_group_top3")
                    wn = a["seeds"][next(iter(a["seeds"]))].get("worst_group")
                    lines.append(f"| {name} | {f['train_n']:,} | {f['test_n']:,} | "
                                 f"{len(f['test_groups'])} | {phase} | {arm} | "
                                 f"{pct(ov)} | {pct(wo)} ({wn or '—'}) |")
        sec += 1

    lines += ["", f"## {sec}. 配对差值（GroupBalance − ERM，折级 cluster bootstrap）", "",
              "| 协议 | 指标 | Δ [95% CI] |", "|---|---|---|"]
    for protocol, s in r.get("summary", {}).items():
        for metric, d in s.get("paired_vs_erm", {}).items():
            lines.append(f"| {protocol} | {metric} | {ci(d)} |")
    sec += 1

    lines += ["", f"## {sec}. 判定", ""]
    for protocol, v in r.get("verdict", {}).items():
        lines.append(f"- **{protocol}**: `{v.get('status')}`"
                     + (f" — worst {ci(v.get('worst'))}；overall {ci(v.get('overall'))}"
                        if v.get("worst") else ""))
    status = r.get("verdict", {}).get("R", {}).get("status", "not_run")
    if status == "positive_evidence":
        lines += ["", "> 双 seed 正向证据；仍只是教练动作一致率，不得解释为胜率提升或改部署。"]
    elif status == "guarded_negative":
        lines += ["", "> 最差赛事正向但总体一致率显著下降超过 1pp，按护栏不得推荐。"]
    else:
        lines += ["", "> 当前数据下未观察到 selector 上的最差赛事增益；不等于证明机制无效。"]

    sec += 1
    lines += ["", f"## {sec}. 边界", "",
              "1. 绝对 Top-3 受冻结候选池 as-of 泄漏影响，不参与比较。",
              "2. 双 seed 的逐折 hit 先按 seed 平均再配对；统计单位是切点/赛事，不是决策。",
              "3. R 按日期切分，部分赛事跨切点；系列赛仍完全不重叠。",
              "4. 只复核静态 GroupBalance；自适应 DRO / CVaR 不在此轮。",
              "5. 不改部署；没有胜率证据。", ""]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
