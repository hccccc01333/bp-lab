"""Combine 4-seed selector reports into paired fold deltas (gap 6, prereg four_seed_power)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from experiment_loto_selector import cluster_boot_delta  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reports", nargs="+", type=Path)
    ap.add_argument("--protocol", default="R")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/four_seed_selector.md")
    args = ap.parse_args()

    folds: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for path in args.reports:
        d = json.loads(path.read_text(encoding="utf-8"))
        for name, f in d.get("folds", {}).get(args.protocol, {}).items():
            folds.setdefault(name, {}).setdefault("phases", {})
            for phase, p in f.get("phases", {}).items():
                target = folds[name]["phases"].setdefault(phase, {})
                for arm, a in p.items():
                    for seed, v in a.get("seeds", {}).items():
                        target.setdefault(arm, {}).setdefault(seed, {})
                        target[arm][seed].update(v)

    all_seeds = sorted({s for f in folds.values() for p in f["phases"].values()
                        for a in p.values() for s in a})
    deltas = {m: [] for m in ("worst_group_top3", "overall", "nll", "brier")}
    for name in sorted(folds):
        per_fold = {m: [] for m in deltas}
        for phase in ("ban", "pick"):
            p = folds[name]["phases"].get(phase, {})
            gb, er = p.get("GroupBalance", {}), p.get("ERM", {})
            shared = sorted(set(gb) & set(er))
            for m in deltas:
                a = [gb[s][m] for s in shared if gb[s].get(m) is not None]
                b = [er[s][m] for s in shared if er[s].get(m) is not None]
                if a and b:
                    per_fold[m].append(float(np.mean(a)) - float(np.mean(b)))
        for m in deltas:
            if per_fold[m]:
                deltas[m].append(float(np.mean(per_fold[m])))
    result = {m: cluster_boot_delta(np.asarray(v), n_boot=5000, seed=0)
              for m, v in deltas.items() if v}

    lines = ["# 4-seed 汇总（selector，GroupBalance − ERM）", "",
             f"> 协议 {args.protocol}；报告：{', '.join(p.name for p in args.reports)}；"
             f"seed 集合：{', '.join(all_seeds)}。", "",
             "| 指标 | Δ [95% CI] | 正折 |", "|---|---:|---:|"]
    for m, d in result.items():
        lines.append(f"| {m} | {100*d['delta']:+.2f} [{100*d['ci95'][0]:+.2f}, "
                     f"{100*d['ci95'][1]:+.2f}] | {d['sign_positive']}/{d['folds']} |")
    w = result.get("worst_group_top3")
    verdict = "positive_evidence" if w and w["sign_positive"] >= 4 and w["ci95"][0] > 0 else "no_evidence"
    lines += ["", f"判定：**{verdict}**（阈值不变：≥4/5 正折且 CI 下界 >0）。", ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out} [{verdict}] seeds={all_seeds}")


if __name__ == "__main__":
    main()
