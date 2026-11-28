"""Summarize preregistered eta/alpha sensitivity and BalancedSampling (gap 4)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from experiment_group_dro import aggregate  # noqa: E402

BASE_ERM = "reports/group_dro_results_R.json"
RUNS = [
    ("GroupDRO eta=0.01 (new)", "reports/dro_eta_0.01.json", "GroupDRO"),
    ("GroupDRO eta=0.05 (baseline)", "reports/group_dro_results_R.json", "GroupDRO"),
    ("GroupDRO eta=0.10 (new)", "reports/dro_eta_0.10.json", "GroupDRO"),
    ("CVaR alpha=0.05 (new)", "reports/dro_alpha_0.05.json", "CVaR"),
    ("CVaR alpha=0.10 (baseline)", "reports/group_dro_results_R.json", "CVaR"),
    ("CVaR alpha=0.20 (new)", "reports/dro_alpha_0.20.json", "CVaR"),
    ("BalancedSampling (exploratory)", "reports/dro_balanced_sampling.json", "BalancedSampling"),
]


def get(path: str, arm: str):
    p = ROOT / path
    if not p.exists():
        return None
    d = copy.deepcopy(json.loads(p.read_text(encoding="utf-8")))
    if d.get("summary", {}).get("R", {}).get("paired_vs_erm", {}).get(arm):
        return d["summary"]["R"]["paired_vs_erm"][arm]
    # single-arm sensitivity runs omit ERM; inject the baseline ERM eval for the
    # same seed/folds so paired deltas remain apples-to-apples.
    base = json.loads((ROOT / BASE_ERM).read_text(encoding="utf-8"))
    for key, fold in d.get("folds", {}).get("R", {}).items():
        b = base["folds"]["R"].get(key)
        if b and "ERM" in b["arms"]:
            fold["arms"]["ERM"] = b["arms"]["ERM"]
    return aggregate(d).get("R", {}).get("paired_vs_erm", {}).get(arm)


def fmt(d):
    if not d or not d.get("worst"):
        return "—"
    w = d["worst"]
    return f"{100*w['delta']:+.2f}pp [{100*w['ci95'][0]:+.2f}, {100*w['ci95'][1]:+.2f}] ({w['sign_positive']}/5)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/robust_objectives_comparison.md")
    args = ap.parse_args()
    lines = ["# 鲁棒目标与超参敏感性（R 协议，vs ERM）", "",
             "> 预注册：docs/robust_objectives_sensitivity_prereg.md。",
             "> 基线报告 `group_dro_results_R.json` 为 seed42 首轮；新点均 seed42、steps=2500。",
             "", "| 配置 | worst-group Top-3 Δ [95% CI] |", "|---|---:|"]
    for label, path, arm in RUNS:
        lines.append(f"| {label} | {fmt(get(path, arm))} |")
    lines += ["", "多重比较未做 Bonferroni 校正；任何正向点都需在 F 协议与新 seed 复核后才能改变结论。", ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
