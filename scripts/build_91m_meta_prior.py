"""Build a compact as-of-date 91m meta prior for runtime scoring.

For each date D, prior[D] is the cross-sectional z-score mean of the 30-day
``赛事`` win/pick/ban rates using only rows with date < D.  The runtime adds
alpha * prior[D] to pick phases and the second ban phase.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_91m_meta_prior import load_daily, rolling_zscores  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--daily", type=Path, default=ROOT / "data/processed/91m/hero_daily.parquet")
    ap.add_argument("--heroes", type=Path, default=ROOT / "data/processed/heroes.parquet")
    ap.add_argument("--spec", type=Path, default=ROOT / "data/models/feature_spec_full.json")
    ap.add_argument("--start", default="2024-10-01")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/91m/meta_prior.npz")
    args = ap.parse_args()

    hero_ids = sorted(int(h) for h in json.loads(args.spec.read_text(encoding="utf-8"))["hero_ids"])
    daily = load_daily(args.daily, start="2024-01-01")
    dates = list(pd.date_range(args.start, args.end, freq="D"))
    feats = rolling_zscores(daily, dates, 30, hero_ids)
    names = ["evt_win_30d", "evt_pick_30d", "evt_ban_30d"]
    mats = [feats[n].to_numpy(dtype=np.float32) for n in names if n in feats]
    if not mats:
        raise SystemExit("no 赛事 features; check daily data")
    prior = np.nanmean(np.stack(mats, axis=0), axis=0)
    prior = np.nan_to_num(prior, nan=0.0, posinf=0.0, neginf=0.0).clip(-3.0, 3.0).astype(np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        dates=np.asarray([d.strftime("%Y-%m-%d") for d in dates]),
        hero_ids=np.asarray(hero_ids, dtype=np.int64),
        prior=prior,
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "dates": len(dates),
                "heroes": len(hero_ids),
                "start": str(dates[0].date()),
                "end": str(dates[-1].date()),
                "nonzero": int((prior != 0).sum()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
