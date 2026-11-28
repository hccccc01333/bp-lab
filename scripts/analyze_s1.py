"""Paired analysis for docs/prereg_conditions_s1.md (BO stratification)."""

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
    "test_bo5": "bench_20261120T193053_0bd464d4_per_decision.csv",
    "test_bo7": "bench_20261120T193107_4bf167fc_per_decision.csv",
    "train_bo3": "bench_20261120T193120_7261f089_per_decision.csv",
}


def main() -> None:
    d = ROOT / "reports" / "bench_conditions_s1"
    frames = {}
    for label, name in FILES.items():
        df = pd.read_csv(d / name)
        df["series_id"] = df["series_id"].fillna(df["league_id"]).astype(str)
        frames[label] = df
    kw = dict(seed=20261120, n_boot=5000, ci=0.95)

    def diff(a: pd.DataFrame, b: pd.DataFrame, metric: str) -> dict:
        shared = np.intersect1d(a.decision_id.unique(), b.decision_id.unique())
        x = a[a.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        y = b[b.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        return cluster_boot(x[metric].to_numpy(float) - y[metric].to_numpy(float),
                            x.series_id.to_numpy(), **kw)

    out: dict = {"protocol": "prereg_conditions_s1.md", "recent_vs_meta": {}, "bo7_vs_bo5": {}}
    series_deltas: dict[str, dict[str, np.ndarray]] = {}
    for label, df in frames.items():
        recent = df[df.algorithm == "recent_window_prior"].sort_values("decision_id").reset_index(drop=True)
        meta = df[df.algorithm == "meta_prior"].sort_values("decision_id").reset_index(drop=True)
        out["recent_vs_meta"][label] = {m: diff(recent, meta, m) for m in ("nll", "top3")}
        series_deltas[label] = {}
        shared = np.intersect1d(recent.decision_id.unique(), meta.decision_id.unique())
        r = recent[recent.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        t = meta[meta.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
        for m in ("nll", "top3"):
            diffs = r[m].to_numpy(float) - t[m].to_numpy(float)
            cl = r.series_id.to_numpy()
            series_deltas[label][m] = np.asarray([diffs[cl == c].mean() for c in np.unique(cl)])

    # BO7 vs BO5 are different games; bootstrap the two independent series-level
    # advantage distributions instead of pairing by decision_id.
    rng = np.random.default_rng(20261120)
    for m in ("nll", "top3"):
        a, b = series_deltas["test_bo7"][m], series_deltas["test_bo5"][m]
        boots = np.asarray([
            rng.choice(a, len(a), replace=True).mean() -
            rng.choice(b, len(b), replace=True).mean() for _ in range(5000)
        ])
        lo, hi = np.quantile(boots, [0.025, 0.975])
        out["bo7_vs_bo5"][m] = {
            "delta": float(a.mean() - b.mean()),
            "ci": [float(lo), float(hi)],
            "ci_level": 0.95,
            "note": "independent two-sample bootstrap; BO7 and BO5 have disjoint decisions",
        }

    dest = d / "paired.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for label, metrics in out["recent_vs_meta"].items():
        for m, v in metrics.items():
            print(f"{label:10s} recent-meta {m:4s} Δ={v['delta']:+.4f} "
                  f"CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]")
    for m, v in out["bo7_vs_bo5"].items():
        print(f"bo7 - bo5   {m:4s} Δ={v['delta']:+.4f} CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]")
    print(f"out: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
