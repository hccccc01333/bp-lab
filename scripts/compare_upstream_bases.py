"""Paired comparison of two selector reports (gap 2: upstream base intervention).

Usage:
    .venv_llm\\Scripts\\python.exe -I scripts/compare_upstream_bases.py \
        reports/upstream_base_erm.json reports/upstream_base_gb.json \
        --out reports/upstream_base_comparison.md --label-g GB-base --label-e ERM-base
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from experiment_loto_selector import cluster_boot_delta  # noqa: E402


def load(path: Path):
    d = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for name, f in d.get("folds", {}).get("R", {}).items():
        for phase, p in f.get("phases", {}).items():
            for arm, a in p.items():
                seeds = a.get("seeds", {})
                if seeds:
                    out[(name, phase, arm)] = {
                        m: float(np.mean([v[m] for v in seeds.values() if v.get(m) is not None]))
                        for m in ("worst_group_top3", "overall", "nll", "brier")
                        if any(v.get(m) is not None for v in seeds.values())
                    }
    return out


def paired(a: dict, b: dict, arm: str, metric: str):
    per_fold = []
    for name in sorted({k[0] for k in a if k[2] == arm} & {k[0] for k in b if k[2] == arm}):
        diffs = []
        for phase in ("ban", "pick"):
            x, y = a.get((name, phase, arm)), b.get((name, phase, arm))
            if x and y and metric in x and metric in y:
                diffs.append(x[metric] - y[metric])
        if diffs:
            per_fold.append(float(np.mean(diffs)))
    if not per_fold:
        return None
    return cluster_boot_delta(np.asarray(per_fold), n_boot=5000, seed=0)


def fmt(d):
    return "—" if not d else f"{100*d['delta']:+.2f}pp [{100*d['ci95'][0]:+.2f}, {100*d['ci95'][1]:+.2f}] ({d['sign_positive']}/{d['folds']})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("erm", type=Path)
    ap.add_argument("gb", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/upstream_base_comparison.md")
    ap.add_argument("--label-g", default="GB-base")
    ap.add_argument("--label-e", default="ERM-base")
    args = ap.parse_args()
    e, g = load(args.erm), load(args.gb)
    lines = [
        "# 干预前移对比：上游 base 的 GroupBalance vs ERM",
        "",
        f"> 预注册：docs/upstream_base_intervention_prereg.md；ERM-base={args.erm.name}，GB-base={args.gb.name}。",
        f"> 主对比 {getattr(args, 'label_g')} − {getattr(args, 'label_e')}；selector 头部固定 ERM。教练动作一致率，不是胜率。",
        "",
        "| 指标 | Δ [95% CI] |", "|---|---|",
    ]
    for m, label in (("worst_group_top3", "worst-group Top-3"), ("overall", "overall Top-3"),
                     ("nll", "listwise NLL"), ("brier", "Brier")):
        lines.append(f"| {label} | {fmt(paired(g, e, 'ERM', m))} |")
    d = paired(g, e, "ERM", "worst_group_top3")
    verdict = ("positive_evidence" if d and d["sign_positive"] >= 4 and d["ci95"][0] > 0
               else "no_evidence")
    lines += ["", f"判定：**{verdict}**（预注册规则：≥4/5 正折且 CI 下界 >0）。", ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out} [{verdict}]")


if __name__ == "__main__":
    main()
