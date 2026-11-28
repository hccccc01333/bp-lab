"""dev1b: is the cross-game resource-value lead league-specific?

dev1 (reports/dev1_summary.md) found beta = +0.0308/SD for unused-pool
*win-rate* value, but left league-stratified slopes undone (series FE absorbs
league levels, not slopes).  This script runs the identical within-FE estimator
per league on the same design, as a robustness check on the lead.  No new data,
no new metric, no new model -- only a slice of the existing regression.

Usage: python -I scripts/dev1b_league_heterogeneity.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import dev1_series_resource_value as dev1  # noqa: E402

GAMES_PARQUET = ROOT / "data/processed/games.parquet"

OUT = ROOT / "reports/dev1b_league_heterogeneity.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metric", default="win_rate")
    ap.add_argument("--bracket", default="赛事")
    ap.add_argument("--lag-days", type=int, default=2)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--min-year", type=int, default=0)
    ap.add_argument("--bo", type=int, default=0)
    ap.add_argument("--game-min", type=int, default=2)
    ap.add_argument("--game-max", type=int, default=99)
    ap.add_argument("--min-series", type=int, default=40)
    args = ap.parse_args()

    d = dev1.build_design(args)
    df = d["df"]
    games = pd.read_parquet(GAMES_PARQUET)
    lid = dict(zip(games["match_id"].astype(str), games["league_id"].astype(str)))
    leagues = pd.read_parquet(ROOT / "data/processed/leagues.parquet")
    lname = dict(zip(leagues["league_id"].astype(str), leagues.get(
        "league_name", pd.Series(dtype=str)).astype(str))) if "league_name" in leagues else {}
    df["league"] = [lid.get(str(x), "unknown") for x in df["series"]]

    out = {"metric": args.metric, "bracket": args.bracket,
           "lag_days": args.lag_days, "leagues": {},
           "note": "Same within-FE estimator as dev1, sliced by league. "
                   "MDE ~0.03/SD applies to the pooled sample; subgroup "
                   "estimates are noisier and are descriptive only."}
    for lg, sub in df.groupby("league"):
        n_series = sub["s"].nunique()
        if n_series < args.min_series:
            continue
        s = sub["s"].to_numpy()
        # Re-index series to a contiguous local range for the within transform.
        uniq = np.unique(s)
        remap = {u: i for i, u in enumerate(uniq)}
        s = np.asarray([remap[u] for u in s])
        y = sub["y"].to_numpy(float)
        X = sub[dev1.COLS].to_numpy(float, copy=True)
        X[:, 0] = (X[:, 0] - X[:, 0].mean()) / max(X[:, 0].std(), 1e-9)
        r = dev1.within_fit(y, X, s, len(uniq), args.boot, 42)
        lo, hi = np.percentile(r["boot"][:, 0], [2.5, 97.5])
        out["leagues"][str(lg)] = {
            "name": lname.get(str(lg), ""), "n_games": int(len(sub)),
            "n_series": int(n_series), "beta": float(r["beta"][0]),
            "cluster_se": float(r["se"][0]),
            "boot_ci95": [float(lo), float(hi)],
        }
        print(f"{lg} {lname.get(str(lg),''):10s} n={len(sub):5d}/{n_series:4d} "
              f"beta={r['beta'][0]:+.4f} SE={r['se'][0]:.4f} "
              f"CI=[{lo:+.4f},{hi:+.4f}]", flush=True)

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {OUT}")


if __name__ == "__main__":
    main()
