"""Paired cluster-bootstrap analysis for the preregistered P0 benchmark.

Reads the per-decision CSV emitted by scripts/bench_smoke.py and computes
paired differences (A - B) for the hypotheses in docs/prereg_p0_baselines.md.
Clusters are series (fallback: league). Deterministic given --seed.

Usage:
    python -I scripts/analyze_bench_p0.py \
        --csv reports/bench_p0/bench_20261120T175808_a7b3f213_per_decision.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

PAIRS = [
    ("h1_recent_vs_meta", "recent_window_prior", "meta_prior", ["nll", "top3", "brier"]),
    ("h2_imitation_vs_meta", "coach_imitation_surrogate", "meta_prior", ["top3", "nll"]),
    ("h3_random_vs_meta", "uniform_legal", "meta_prior", ["top3", "nll"]),
    ("h4_ilp_vs_recent", "ilp_lineup", "recent_window_prior", ["top3", "nll"]),
    ("h4_dp_vs_recent", "series_dp_marginal", "recent_window_prior", ["top3", "nll"]),
    ("bonus_91m_vs_meta", "meta_prior_lagged_91m", "meta_prior", ["top3", "nll"]),
]


def cluster_boot(d: np.ndarray, clusters: np.ndarray, *, seed: int, n_boot: int,
                 ci: float) -> dict:
    """Paired bootstrap resampling whole clusters; d is one value per row."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    means = {c: float(d[clusters == c].mean()) for c in uniq}
    vals = np.asarray([means[c] for c in uniq])
    boots = np.asarray([
        vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n_boot)
    ])
    lo, hi = np.quantile(boots, [(1 - ci) / 2, (1 + ci) / 2])
    pos, neg, ties = int((vals > 0).sum()), int((vals < 0).sum()), int((vals == 0).sum())
    return {
        "delta": float(vals.mean()),
        "ci": [float(lo), float(hi)],
        "ci_level": ci,
        "n_clusters": int(len(uniq)),
        "sign": {"positive": pos, "negative": neg, "ties": ties},
    }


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
        "protocol": "prereg_p0_baselines.md",
        "cluster": "series",
        "seed": args.seed,
        "n_boot": args.n_boot,
        "n_rows": int(len(frame)),
        "pairs": {},
    }

    for name, a, b, metrics in PAIRS:
        fa = frame[frame.algorithm == a]
        fb = frame[frame.algorithm == b]
        shared = np.intersect1d(fa.decision_id.unique(), fb.decision_id.unique())
        fa = fa[fa.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        fb = fb[fb.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        assert len(fa) == len(fb) and len(fa) > 0, f"empty pair {a} vs {b}"
        clusters = fa.series_id.to_numpy()
        out["pairs"][name] = {
            "a": a, "b": b,
            "n_decisions": int(len(fa)),
            "metrics": {
                m: cluster_boot(
                    fa[m].to_numpy(float) - fb[m].to_numpy(float), clusters,
                    seed=args.seed, n_boot=args.n_boot, ci=args.ci,
                )
                for m in metrics
            },
        }

    dest = Path(args.out) if args.out else csv.parent / "paired.json"
    if not dest.is_absolute():
        dest = ROOT / dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    for name, payload in out["pairs"].items():
        m = payload["metrics"]
        key = "nll" if "nll" in m else "top3"
        d = m[key]
        print(f"{name:26s} {key:4s} Δ={d['delta']:+.4f} "
              f"CI=[{d['ci'][0]:+.4f},{d['ci'][1]:+.4f}] "
              f"sign {d['sign']['positive']}/{d['sign']['negative']}/{d['sign']['ties']}")
    print(f"out: {dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest}")


if __name__ == "__main__":
    main()
