"""Build a global patch calendar from Camp hero balance-change dates.

Change dates within 7 days are clustered into one patch window.  Each game day
maps to the latest patch start <= that day.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHANGES = ROOT / "data/processed/hero_version_changes.parquet"
OUT = ROOT / "data/processed/patch_calendar.npz"
REPORT = ROOT / "reports/patch_calendar.json"


def main() -> None:
    c = pd.read_parquet(CHANGES)
    c["date"] = pd.to_datetime(c["date"])
    c = c[c["date"] >= "2024-01-01"].copy()
    dates = sorted(c["date"].dt.date.unique())
    clusters: list[list] = []
    cur = [dates[0]]
    for d in dates[1:]:
        if (pd.Timestamp(d) - pd.Timestamp(cur[-1])).days <= 7:
            cur.append(d)
        else:
            clusters.append(cur)
            cur = [d]
    clusters.append(cur)
    starts = [pd.Timestamp(cl[0]) for cl in clusters]
    sizes = [
        int(((c["date"] >= pd.Timestamp(cl[0])) & (c["date"] <= pd.Timestamp(cl[-1]))).sum())
        for cl in clusters
    ]

    days = pd.date_range("2024-10-01", "2026-11-06", freq="D")
    patch_id = np.searchsorted(np.asarray(starts), days, side="right") - 1
    patch_id = np.maximum(patch_id, 0).astype(np.int64)
    np.savez(
        OUT,
        dates=np.asarray([d.strftime("%Y-%m-%d") for d in days]),
        patch_id=patch_id,
        patch_starts=np.asarray([s.strftime("%Y-%m-%d") for s in starts]),
        patch_sizes=np.asarray(sizes, dtype=np.int64),
    )
    report = {
        "patches": len(starts),
        "starts": [s.strftime("%Y-%m-%d") for s in starts],
        "sizes": sizes,
        "first_day_patch": int(patch_id[0]),
        "last_day_patch": int(patch_id[-1]),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("patches", "first_day_patch", "last_day_patch")}, ensure_ascii=False, indent=2))
    print(f"[patch] wrote {OUT}")


if __name__ == "__main__":
    main()
