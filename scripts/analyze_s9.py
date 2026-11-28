"""Paired analysis for docs/prereg_s9_sequence_opponent.md."""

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
    ("h1_seq_vs_meta", "seq_opponent_gru", "meta_prior"),
    ("h2_seq_vs_dron", "seq_opponent_gru", "dron_opponent_embed"),
    ("h3_recent_vs_seq", "recent_window_prior", "seq_opponent_gru"),
    ("h4_seq_nll_vs_dron", "seq_opponent_gru", "dron_opponent_embed"),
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
    out: dict = {"protocol": "prereg_s9_sequence_opponent.md", "pairs": {}}
    for name, a, b in PAIRS:
        fa = frame[frame.algorithm == a].sort_values("decision_id").reset_index(drop=True)
        fb = frame[frame.algorithm == b].sort_values("decision_id").reset_index(drop=True)
        shared = np.intersect1d(fa.decision_id.unique(), fb.decision_id.unique())
        fa = fa[fa.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        fb = fb[fb.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        out["pairs"][name] = {
            m: cluster_boot(fa[m].to_numpy(float) - fb[m].to_numpy(float),
                            fa.series_id.to_numpy(), **kw)
            for m in ("top3", "nll")
        }
    dest = csv.parent / "paired.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, metrics in out["pairs"].items():
        for m, v in metrics.items():
            print(f"{name:20s} {m:4s} Δ={v['delta']:+.4f} "
                  f"CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] "
                  f"sign {v['sign']['positive']}/{v['sign']['negative']}/{v['sign']['ties']}")
    print(f"out: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
