"""Paired analysis for docs/prereg_conditions_s7.md (DRON gain attribution)."""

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

PAIRS = [
    ("dron_vs_meta", "dron_opponent_embed", "meta_prior", ["top3", "nll"]),
    ("team_vs_meta", "team_conditional_prior", "meta_prior", ["top3", "nll"]),
    ("dron_vs_team", "dron_opponent_embed", "team_conditional_prior", ["top3", "nll"]),
    ("team_recent_vs_recent", "team_conditional_recent", "recent_window_prior", ["top3", "nll"]),
    ("recent_vs_team_recent", "recent_window_prior", "team_conditional_recent", ["top3", "nll"]),
]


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
    out: dict = {"protocol": "prereg_conditions_s7.md", "pairs": {}}
    for name, a, b, metrics in PAIRS:
        fa = frame[frame.algorithm == a].sort_values("decision_id").reset_index(drop=True)
        fb = frame[frame.algorithm == b].sort_values("decision_id").reset_index(drop=True)
        shared = np.intersect1d(fa.decision_id.unique(), fb.decision_id.unique())
        fa = fa[fa.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        fb = fb[fb.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        out["pairs"][name] = {
            "n_decisions": int(len(fa)),
            "metrics": {
                m: cluster_boot(fa[m].to_numpy(float) - fb[m].to_numpy(float),
                                fa.series_id.to_numpy(), **kw)
                for m in metrics
            },
        }
    dest = csv.parent / "paired.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, payload in out["pairs"].items():
        for m, v in payload["metrics"].items():
            print(f"{name:24s} {m:4s} Δ={v['delta']:+.4f} "
                  f"CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] "
                  f"sign {v['sign']['positive']}/{v['sign']['negative']}/{v['sign']['ties']}")
    print(f"out: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
