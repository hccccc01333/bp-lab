"""Paired analysis for docs/prereg_conditions_s3.md (information-set ablation)."""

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
    "full": "bench_20261120T191757_5a4f0c34_per_decision.csv",
    "hidden": "bench_20261120T191829_5e1f5c0e_per_decision.csv",
}
ALGOS = ["uniform_legal", "recent_window_prior", "pimc_determinization",
         "gumbel_mcts_lite", "one_step_rosmo"]


def main() -> None:
    d = ROOT / "reports" / "bench_conditions_s3"
    frames = {}
    for mode, name in FILES.items():
        df = pd.read_csv(d / name)
        df["series_id"] = df["series_id"].fillna(df["league_id"]).astype(str)
        frames[mode] = df

    kw = dict(seed=20261120, n_boot=5000, ci=0.95)

    def diff(a: pd.DataFrame, b: pd.DataFrame, metric: str) -> dict:
        shared = np.intersect1d(a.decision_id.unique(), b.decision_id.unique())
        x = a[a.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        y = b[b.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        return cluster_boot(x[metric].to_numpy(float) - y[metric].to_numpy(float),
                            x.series_id.to_numpy(), **kw)

    out: dict = {"protocol": "prereg_conditions_s3.md", "modes": {}, "gap_vs_window": {}}
    for algo in ALGOS:
        x = frames["hidden"][frames["hidden"].algorithm == algo].sort_values("decision_id").reset_index(drop=True)
        y = frames["full"][frames["full"].algorithm == algo].sort_values("decision_id").reset_index(drop=True)
        out["modes"][algo] = {m: diff(x, y, m) for m in ("nll", "top3")}

    for mode, df in frames.items():
        w = df[df.algorithm == "recent_window_prior"].sort_values("decision_id").reset_index(drop=True)
        out["gap_vs_window"][mode] = {}
        for algo in ("pimc_determinization", "gumbel_mcts_lite", "one_step_rosmo"):
            x = df[df.algorithm == algo].sort_values("decision_id").reset_index(drop=True)
            out["gap_vs_window"][mode][algo] = {m: diff(x, w, m) for m in ("nll", "top3")}

    dest = d / "paired.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for algo, metrics in out["modes"].items():
        for m, v in metrics.items():
            print(f"{algo:26s} hidden-full {m:4s} Δ={v['delta']:+.4f} "
                  f"CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]")
    for mode, payload in out["gap_vs_window"].items():
        for algo, metrics in payload.items():
            v = metrics["nll"]
            print(f"GAP {mode:7s} {algo:26s} ΔNLL={v['delta']:+.4f} "
                  f"CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]")
    print(f"out: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
