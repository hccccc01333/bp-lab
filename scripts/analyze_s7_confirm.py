"""Paired confirmation for docs/prereg_s7_confirm.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_bench_p0 import cluster_boot  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    args = ap.parse_args()
    csv = Path(args.csv)
    if not csv.is_absolute():
        csv = ROOT / csv
    frame = pd.read_csv(csv)
    frame["series_id"] = frame["series_id"].fillna(frame["league_id"]).astype(str)
    kw = dict(seed=20261120, n_boot=5000, ci=0.95)
    a = frame[frame.algorithm == "team_conditional_recent"].sort_values("decision_id").reset_index(drop=True)
    b = frame[frame.algorithm == "recent_window_prior"].sort_values("decision_id").reset_index(drop=True)
    shared = np.intersect1d(a.decision_id.unique(), b.decision_id.unique())
    a = a[a.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
    b = b[b.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
    out = {
        "protocol": "prereg_s7_confirm.md",
        "n_decisions": int(len(a)),
        "metrics": {
            m: cluster_boot(a[m].to_numpy(float) - b[m].to_numpy(float),
                            a.series_id.to_numpy(), **kw)
            for m in ("top3", "nll", "top1")
        },
    }
    dest = csv.parent / "paired.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for m, v in out["metrics"].items():
        print(f"{m:4s} Δ={v['delta']:+.4f} CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] "
              f"sign {v['sign']['positive']}/{v['sign']['negative']}/{v['sign']['ties']}")
    print(f"out: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
