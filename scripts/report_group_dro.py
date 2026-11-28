"""Render reports/group_dro_results.json into a readable Markdown report.

Usage:
    .venv_llm\\Scripts\\python.exe -I scripts/report_group_dro.py \
        reports/group_dro_results.json --out reports/group_dro_results.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(x, nd=4):
    if x is None:
        return "—"
    return f"{float(x):.{nd}f}"


def fmt_pct(x, nd=2):
    if x is None:
        return "—"
    return f"{100.0 * float(x):.{nd}f}"


def ci_str(d):
    if not d:
        return "—"
    return f"{100.0*d['delta']:+.2f}pp [{100.0*d['ci95'][0]:+.2f}, {100.0*d['ci95'][1]:+.2f}] ({d['sign_positive']}/{d['folds']})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("json", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports/group_dro_results.md"))
    args = ap.parse_args()
    r = json.loads(args.json.read_text(encoding="utf-8"))

    lines = [
        "# Group DRO 跨赛事泛化实验：结果报告",
        "",
        f"> 预注册协议：[docs/group_dro_protocol.md](../docs/group_dro_protocol.md)；"
        f"生成于 {r.get('created', '?')}；耗时 {r.get('elapsed_sec', '?')}s。",
        "",
        "**预注册判定规则**：Keep a robust arm only if it improves worst-group Top-3 in ≥4/5 "
        "rolling cutoffs with a tournament/cutoff-cluster bootstrap 95% CI lower bound > 0, "
        "and does not reduce overall Top-3 by more than 1pp. 指标是教练动作模仿精度，不是胜率。",
        "",
        "## 1. 配置",
        "",
        "| 项 | 值 |",
        "|---|---|",
    ]
    cfg = r.get("config", {})
    for k in ("protocol", "arms", "seeds", "steps", "val_every", "patience",
              "batch_size", "lr", "eta", "alpha", "hidden", "dropout"):
        if k in cfg:
            lines.append(f"| {k} | `{cfg[k]}` |")
    lines += [
        "",
        "## 2. 数据",
        "",
        f"- 决策数 {r['data']['n_decisions']:,}；系列赛 {r['data']['n_series']}；英雄 {r['data']['n_heroes']}。",
        "- 回放丢弃：" + str(r["data"]["replay_issues"].get("issues", {})),
        "",
        "| 赛事 | 局数 |",
        "|---|---:|",
    ]
    for t in r["data"]["tournaments"]:
        lines.append(f"| {t['id']} {t['name']} | {t['n_games']} |")

    sec = 3
    for protocol in ("R", "F"):
        folds = r.get("folds", {}).get(protocol, {})
        if not folds:
            continue
        title = "主协议 R：滚动起点 + 累积测试" if protocol == "R" else "副协议 F：按赛事前向链"
        lines += ["", f"## {sec}. {title}", "",
                  "| 折 | n_train | n_test | 测试组 | 臂 | overall Top-3 | worst-group Top-3 | best step |",
                  "|---|---:|---:|---|---|---:|---:|---:|"]
        for name, f in folds.items():
            for arm, a in f["arms"].items():
                ev = a["eval"]
                lines.append(
                    f"| {name} | {f['train_n']:,} | {f['test_n']:,} | "
                    f"{len(f['test_groups'])} | {arm} | {fmt_pct(ev['top3'])} | "
                    f"{fmt_pct(ev['worst_group_top3'])} ({ev['worst_group_name'] or '—'}) | "
                    f"{a.get('train', {}).get('best_step', '—')} |"
                )
        sec += 1

    lines += ["", f"## {sec}. 配对差值（相对 ERM，折级 cluster bootstrap 95% CI）", "",
              "| 协议 | 臂 | 指标 | Δ [95% CI] |",
              "|---|---|---|---|"]
    for protocol, s in r.get("summary", {}).items():
        for arm, pairs in s.get("paired_vs_erm", {}).items():
            for metric, d in pairs.items():
                lines.append(f"| {protocol} | {arm} | {metric} | {ci_str(d)} |")
        if s.get("erm_worst_mean") is not None:
            lines.append(f"| {protocol} | ERM | worst（绝对基准） | {fmt_pct(s['erm_worst_mean'])} |")

    sec += 1
    lines += ["", f"## {sec}. 判定", ""]
    for protocol, v in r.get("verdict", {}).items():
        lines.append(f"- **{protocol}**: `{v.get('status')}`"
                     + (f" — worst Δ {ci_str(v.get('worst'))}；overall Δ {ci_str(v.get('overall'))}"
                        if v.get("worst") else ""))

    status = r.get("verdict", {}).get("R", {}).get("status", "not_run")
    if status == "positive_evidence":
        lines += ["", "> 这是单 seed 初筛的正向证据；按协议 §7/§10，必须补 42/43 双 seed 复核后才允许写正面结论，"
                      "且不得解释为胜率提升。"]
    elif status == "guarded_negative":
        lines += ["", "> 最差赛事指标为正，但总体一致率显著下降超过 1pp，按护栏不得推荐。"]
    elif status == "no_evidence":
        lines += ["", "> 当前数据下未观察到 Group DRO 的最差赛事增益；这不等于证明 DRO 无效。"]
    else:
        lines += ["", "> 有效折不足或实验未运行，本轮为 `inconclusive`，不得外推。"]

    sec += 1
    lines += [
        "",
        f"## {sec}. 边界",
        "",
        "1. Top-3 是教练动作一致率，不是胜率或策略强度；本实验不评价博弈收益。",
        "2. 组标签只按赛事；版本 / BO 赛制交叉组未纳入，避免多重比较。",
        "3. `DraftPolicy`（集合式浅模型）与部署 selector（序列 + 宽候选池）不同架构，结果不可直接平移。",
        "4. R 协议的 test 是累积窗口，赛事差异与版本漂移在本轮不可分离。",
        "",
        f"## {sec + 1}. 复现",
        "",
        "```bash",
        ".venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py --protocol both --seeds 42 \\",
        "  --steps 2500 --report reports/group_dro_results.json",
        ".venv_llm\\Scripts\\python.exe -I scripts/report_group_dro.py reports/group_dro_results.json",
        "```",
        "",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
