"""Summarize alternative robustness-unit experiments (gap 3, prereg docs/group_units_prereg.md)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODES = ["tournament", "patch", "tournament_patch", "bo", "tournament_bo"]


def verdict(path: Path):
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    r = d.get("summary", {}).get("R", {})
    p = r.get("paired_vs_erm", {})
    return {"folds": r.get("n_folds", 0), "worst": p.get("worst"), "overall": p.get("overall")}


def fmt(d):
    if not d:
        return "—"
    return f"{100*d['delta']:+.2f}pp [{100*d['ci95'][0]:+.2f}, {100*d['ci95'][1]:+.2f}] ({d['sign_positive']}/{d['folds']})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/group_units_comparison.md")
    args = ap.parse_args()
    paths = {m: (ROOT / f"reports/selector_group_balance_results.json" if m == "tournament"
                 else ROOT / f"reports/group_units_{m}.json") for m in MODES}
    lines = [
        "# 替代鲁棒单元对比（GroupBalance − ERM，R 协议）",
        "",
        "> 预注册：docs/group_units_prereg.md；同一冻结缓存、同一模型、同一预算，只换 GroupBalance 的组标签。",
        "",
        "| 组定义 | worst-group Top-3 Δ | overall Top-3 Δ | 判定 |",
        "|---|---:|---:|---|",
    ]
    any_pos = False
    for m in MODES:
        v = verdict(paths[m])
        if not v:
            lines.append(f"| {m} | 未运行 | 未运行 | — |")
            continue
        w = v["worst"]
        pos = bool(w and w["sign_positive"] >= 4 and w["ci95"][0] > 0)
        any_pos |= pos
        lines.append(f"| {m} | {fmt(w)} | {fmt(v['overall'])} | "
                     f"{'positive_evidence' if pos else 'no_evidence'} |")
    lines += ["", ("至少一种组定义出现正向；按预注册需在 F 协议与新 seed 复核后才能改变结论。"
                   if any_pos else
                   "所有组定义均无正向证据；「赛事级再平衡无效」不是分组口径 artifact。"), ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
