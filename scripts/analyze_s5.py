"""Paired analysis for docs/prereg_conditions_s5.md (training-data ablation)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_bench_p0 import cluster_boot  # noqa: E402

FILES = {
    0.1: "bench_20261120T190132_988e9f5e_per_decision.csv",
    0.5: "bench_20261120T190314_f6f6ca24_per_decision.csv",
    1.0: "bench_20261120T190949_90d97f95_per_decision.csv",
}
ALGOS = ["recent_window_prior", "coach_imitation_surrogate", "masked_bc",
         "listnet_hero_id", "behavior_transformer", "one_step_rosmo", "uniform_legal"]
WINDOW = "recent_window_prior"


def main() -> None:
    d = ROOT / "reports" / "bench_conditions_s5"
    frames = {}
    for frac, name in FILES.items():
        df = pd.read_csv(d / name)
        df["series_id"] = df["series_id"].fillna(df["league_id"]).astype(str)
        frames[frac] = df

    kw = dict(seed=20261120, n_boot=5000, ci=0.95)
    out: dict = {"protocol": "prereg_conditions_s5.md", "levels": {}}

    def diff(a: pd.DataFrame, b: pd.DataFrame, metric: str) -> dict:
        shared = np.intersect1d(a.decision_id.unique(), b.decision_id.unique())
        x = a[a.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        y = b[b.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        return cluster_boot(x[metric].to_numpy(float) - y[metric].to_numpy(float),
                            x.series_id.to_numpy(), **kw)

    for algo in ALGOS:
        sub = {f: df[df.algorithm == algo].sort_values("decision_id").reset_index(drop=True)
               for f, df in frames.items()}
        out["levels"][algo] = {
            "frac_0.1_vs_1.0": {m: diff(sub[0.1], sub[1.0], m) for m in ("nll", "top3")},
            "frac_0.5_vs_1.0": {m: diff(sub[0.5], sub[1.0], m) for m in ("nll", "top3")},
        }

    out["gap_vs_window"] = {}
    for frac, df in frames.items():
        w = df[df.algorithm == WINDOW].sort_values("decision_id").reset_index(drop=True)
        out["gap_vs_window"][f"frac_{frac}"] = {}
        for algo in ALGOS:
            if algo in (WINDOW, "uniform_legal"):
                continue
            x = df[df.algorithm == algo].sort_values("decision_id").reset_index(drop=True)
            out["gap_vs_window"][f"frac_{frac}"][algo] = {
                m: diff(x, w, m) for m in ("nll", "top3")
            }

    dest = d / "paired.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for algo, payload in out["levels"].items():
        for key, metrics in payload.items():
            v = metrics["nll"]
            print(f"{algo:27s} {key:18s} ΔNLL={v['delta']:+.4f} "
                  f"CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]")
    for frac, payload in out["gap_vs_window"].items():
        for algo, metrics in payload.items():
            v = metrics["nll"]
            print(f"GAP {frac:8s} {algo:27s} ΔNLL={v['delta']:+.4f} "
                  f"CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]")
    print(f"out: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
