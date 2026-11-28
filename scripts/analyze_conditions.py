"""Paired analysis for docs/prereg_conditions_batch1.md (S4 window / S2 global BP).

Joins per-decision CSVs from several condition runs by decision_id, so paired
cluster-bootstrap CIs can be computed across conditions on the same decisions.
"""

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

S4_FILES = {
    14: "bench_20261120T185141_8f68a6c8_per_decision.csv",
    30: "bench_20261120T185154_2b5bd9f9_per_decision.csv",
    60: "bench_20261120T185207_54e89d0e_per_decision.csv",
    120: "bench_20261120T185220_e2637d00_per_decision.csv",
    240: "bench_20261120T185233_481b8dc8_per_decision.csv",
}
S2_FILES = {
    "on": "bench_20261120T185256_52a1a369_per_decision.csv",
    "off": "bench_20261120T185309_b5c1a39d_per_decision.csv",
}
ALGO = "recent_window_prior"


def load(dirpath: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(dirpath / name)
    df["series_id"] = df["series_id"].fillna(df["league_id"]).astype(str)
    return df[df.algorithm == ALGO].sort_values("decision_id").reset_index(drop=True)


def paired(a: pd.DataFrame, b: pd.DataFrame, metric: str, *, seed: int,
           n_boot: int, ci: float) -> dict:
    shared = np.intersect1d(a.decision_id.unique(), b.decision_id.unique())
    x = a[a.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
    y = b[b.decision_id.isin(shared)].sort_values("decision_id").reset_index(drop=True)
    return cluster_boot(x[metric].to_numpy(float) - y[metric].to_numpy(float),
                        x.series_id.to_numpy(), seed=seed, n_boot=n_boot, ci=ci)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="reports/bench_conditions")
    ap.add_argument("--seed", type=int, default=20261120)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--ci", type=float, default=0.95)
    args = ap.parse_args()

    d = Path(args.dir)
    if not d.is_absolute():
        d = ROOT / d
    kw = dict(seed=args.seed, n_boot=args.n_boot, ci=args.ci)
    out: dict = {"protocol": "prereg_conditions_batch1.md", "s4": {}, "s2": {}}

    base60 = load(d, S4_FILES[60])
    for w, name in S4_FILES.items():
        cur = load(d, name)
        out["s4"][f"window_{w}"] = {
            m: paired(cur, base60, m, **kw) if w != 60 else
               {"delta": 0.0, "ci": [0.0, 0.0], "sign": {"positive": 0, "negative": 0, "ties": 0}}
            for m in ("nll", "top3")
        }

    on = load(d, S2_FILES["on"])
    off = load(d, S2_FILES["off"])
    out["s2"]["global_off_vs_on"] = {m: paired(off, on, m, **kw) for m in ("nll", "top3")}

    # Within-condition advantage of the recent-window prior over static meta.
    for label, fname in S2_FILES.items():
        full = pd.read_csv(d / fname)
        full["series_id"] = full["series_id"].fillna(full["league_id"]).astype(str)
        recent = full[full.algorithm == ALGO].sort_values("decision_id").reset_index(drop=True)
        meta = full[full.algorithm == "meta_prior"].sort_values("decision_id").reset_index(drop=True)
        out["s2"][f"recent_vs_meta_{label}"] = {
            m: cluster_boot(recent[m].to_numpy(float) - meta[m].to_numpy(float),
                            recent.series_id.to_numpy(), **kw)
            for m in ("nll", "top3")
        }

    dest = d / "paired.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for axis, payload in out.items():
        if not isinstance(payload, dict):
            continue
        for cond, metrics in payload.items():
            for m, v in metrics.items():
                print(f"{axis} {cond:20s} {m:4s} Δ={v['delta']:+.4f} "
                      f"CI=[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]")
    print(f"out: {dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest}")


if __name__ == "__main__":
    main()
