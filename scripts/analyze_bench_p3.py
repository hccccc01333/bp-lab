"""Paired analysis for docs/prereg_p3_combinatorial_opponent.md."""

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
    ("h1_cpsat_vs_ilp", "cpsat_lineup", "ilp_lineup", ["top3", "nll"]),
    ("h2_dron_vs_meta", "dron_opponent_embed", "meta_prior", ["top3", "nll"]),
    ("h2_psro_vs_meta", "psro_lite_br", "meta_prior", ["top3", "nll"]),
    ("h3_recent_vs_cpsat", "recent_window_prior", "cpsat_lineup", ["top3", "nll"]),
    ("h3_recent_vs_dron", "recent_window_prior", "dron_opponent_embed", ["top3", "nll"]),
    ("h3_recent_vs_sdp_full", "recent_window_prior", "series_dp_full", ["top3", "nll"]),
    ("h3_recent_vs_bwk", "recent_window_prior", "bwk_primal_dual", ["top3", "nll"]),
    ("h3_recent_vs_lazy", "recent_window_prior", "lazy_submodular_greedy", ["top3", "nll"]),
    ("bonus_sdp_full_vs_marginal", "series_dp_full", "series_dp_marginal", ["top3", "nll"]),
    ("bonus_blind_vs_recent", "blind_g7_batch", "recent_window_prior", ["top3", "nll"]),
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
    out: dict = {"protocol": "prereg_p3_combinatorial_opponent.md", "pairs": {}}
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
            print(f"{name:28s} {m:4s} Δ={v['delta']:+.4f} "
                  f"CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] "
                  f"sign {v['sign']['positive']}/{v['sign']['negative']}/{v['sign']['ties']}")
    print(f"out: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
