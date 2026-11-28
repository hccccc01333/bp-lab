"""Paired analysis for docs/prereg_s8_league_robustness.md (per league)."""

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
    ("recent_vs_meta", "recent_window_prior", "meta_prior"),
    ("recent_vs_lagged", "recent_window_prior", "meta_prior_lagged_91m"),
    ("team_vs_recent", "team_conditional_recent", "recent_window_prior"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csvs", nargs="+", required=True)
    args = ap.parse_args()
    kw = dict(seed=20261120, n_boot=5000, ci=0.95)
    out: dict = {"protocol": "prereg_s8_league_robustness.md", "leagues": {}}
    for raw in args.csvs:
        csv = Path(raw)
        if not csv.is_absolute():
            csv = ROOT / csv
        frame = pd.read_csv(csv)
        frame["series_id"] = frame["series_id"].fillna(frame["league_id"]).astype(str)
        league = str(frame["league_id"].iloc[0])
        entry: dict = {"n_decisions": int(len(frame)), "pairs": {}}
        for name, a, b in PAIRS:
            fa = frame[frame.algorithm == a].sort_values("decision_id").reset_index(drop=True)
            fb = frame[frame.algorithm == b].sort_values("decision_id").reset_index(drop=True)
            shared = np.intersect1d(fa.decision_id.unique(), fb.decision_id.unique())
            fa = fa[fa.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
            fb = fb[fb.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
            entry["pairs"][name] = {
                m: cluster_boot(fa[m].to_numpy(float) - fb[m].to_numpy(float),
                                fa.series_id.to_numpy(), **kw)
                for m in ("top3", "nll")
            }
        out["leagues"][league] = entry
    dest = ROOT / "reports/bench_leagues/paired.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for league, entry in out["leagues"].items():
        for name, metrics in entry["pairs"].items():
            for m, v in metrics.items():
                print(f"{league} {name:18s} {m:4s} Δ={v['delta']:+.4f} "
                      f"CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]")
    print(f"out: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
