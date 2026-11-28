"""Paired analysis for docs/prereg_btl_value_input.md."""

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
    ("h1_btl_prior_vs_meta", "btl_hero_strength", "meta_prior"),
    ("h2_btl_ilp_vs_ilp", "btl_lineup", "ilp_lineup"),
    ("h3_btl_onestep_vs_rosmo", "btl_one_step", "one_step_rosmo"),
    ("h4_recent_vs_btl_prior", "recent_window_prior", "btl_hero_strength"),
    ("h4_recent_vs_btl_ilp", "recent_window_prior", "btl_lineup"),
    ("h4_recent_vs_btl_onestep", "recent_window_prior", "btl_one_step"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    args = ap.parse_args()
    path = Path(args.csv)
    if not path.is_absolute():
        path = ROOT / path
    frame = pd.read_csv(path)
    frame["series_id"] = frame["series_id"].fillna(frame["league_id"]).astype(str)
    kw = dict(seed=20261120, n_boot=5000, ci=0.95)
    out: dict = {"protocol": "prereg_btl_value_input.md", "pairs": {}}
    for name, a, b in PAIRS:
        fa = frame[frame.algorithm == a].sort_values("decision_id").reset_index(drop=True)
        fb = frame[frame.algorithm == b].sort_values("decision_id").reset_index(drop=True)
        shared = np.intersect1d(fa.decision_id.unique(), fb.decision_id.unique())
        fa = fa[fa.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        fb = fb[fb.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        if len(fa) == 0:
            out["pairs"][name] = {"error": "no shared decisions"}
            continue
        out["pairs"][name] = {
            m: cluster_boot(fa[m].to_numpy(float) - fb[m].to_numpy(float), fa.series_id.to_numpy(), **kw)
            for m in ("top3", "nll")
        }
    dest = path.parent / "paired.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, metrics in out["pairs"].items():
        if "error" in metrics:
            print(f"{name:28s} {metrics['error']}")
            continue
        for m, v in metrics.items():
            print(f"{name:28s} {m:4s} Δ={v['delta']:+.4f} "
                  f"CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]")
    print(f"out: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
