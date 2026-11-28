"""Paired cluster-bootstrap analysis for docs/prereg_p1_first_batch.md."""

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
    ("h1_listnet_vs_bc", "listnet_hero_id", "masked_bc", ["top3", "nll"]),
    ("h2_pimc_vs_meta", "pimc_determinization", "meta_prior", ["nll", "top3"]),
    ("h2_gumbel_vs_meta", "gumbel_mcts_lite", "meta_prior", ["nll", "top3"]),
    ("h2_rosmo_vs_meta", "one_step_rosmo", "meta_prior", ["nll", "top3"]),
    ("h3_rm_vs_recent", "rm_plus_reduced", "recent_window_prior", ["top3", "nll"]),
    ("h3_cfr_vs_recent", "cfr_plus_reduced", "recent_window_prior", ["top3", "nll"]),
    ("h3_dcfr_vs_recent", "dcfr_reduced", "recent_window_prior", ["top3", "nll"]),
    ("h3_qre_vs_recent", "qre_logit", "recent_window_prior", ["top3", "nll"]),
    ("h4_recent_vs_rosmo", "recent_window_prior", "one_step_rosmo", ["top3", "nll"]),
    ("h4_recent_vs_gumbel", "recent_window_prior", "gumbel_mcts_lite", ["top3", "nll"]),
    ("bonus_pimc_vs_recent", "pimc_determinization", "recent_window_prior", ["top1", "top3", "nll"]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seed", type=int, default=20261120)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--ci", type=float, default=0.95)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    csv = Path(args.csv)
    if not csv.is_absolute():
        csv = ROOT / csv
    frame = pd.read_csv(csv)
    frame["series_id"] = frame["series_id"].fillna(frame["league_id"]).astype(str)

    out: dict = {
        "source_csv": str(csv.relative_to(ROOT)) if csv.is_relative_to(ROOT) else str(csv),
        "protocol": "prereg_p1_first_batch.md",
        "cluster": "series",
        "seed": args.seed,
        "n_boot": args.n_boot,
        "pairs": {},
    }
    for name, a, b, metrics in PAIRS:
        fa = frame[frame.algorithm == a]
        fb = frame[frame.algorithm == b]
        shared = np.intersect1d(fa.decision_id.unique(), fb.decision_id.unique())
        fa = fa[fa.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        fb = fb[fb.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        out["pairs"][name] = {
            "a": a, "b": b, "n_decisions": int(len(fa)),
            "metrics": {
                m: cluster_boot(fa[m].to_numpy(float) - fb[m].to_numpy(float),
                                fa.series_id.to_numpy(), seed=args.seed,
                                n_boot=args.n_boot, ci=args.ci)
                for m in metrics
            },
        }

    dest = Path(args.out) if args.out else csv.parent / "paired.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, payload in out["pairs"].items():
        for m, d in payload["metrics"].items():
            print(f"{name:26s} {m:4s} Δ={d['delta']:+.4f} "
                  f"CI=[{d['ci'][0]:+.4f},{d['ci'][1]:+.4f}] "
                  f"sign {d['sign']['positive']}/{d['sign']['negative']}/{d['sign']['ties']}")
    print(f"out: {dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest}")


if __name__ == "__main__":
    main()
