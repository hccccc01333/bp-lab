"""Build point-in-time patch-descriptor vectors from hero change history.

For each calendar day and hero, the descriptor contains the latest balance
change direction/magnitude, decayed over 60 days.  The vector is fixed-size
(124 hero slots + 4 global scalars), so it generalizes to a new patch without
a categorical patch id.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHANGES = ROOT / "data/processed/hero_version_changes.parquet"
OUT = ROOT / "data/processed/patch_descriptors.npz"
REPORT = ROOT / "reports/patch_descriptors.json"


def main() -> None:
    spec = json.loads((ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))
    hero_ids = [int(x) for x in spec["hero_ids"]]
    hidx = {h: i for i, h in enumerate(hero_ids)}
    c = pd.read_parquet(CHANGES)
    c["date"] = pd.to_datetime(c["date"])
    c = c[c["date"] >= "2024-01-01"].copy()
    days = pd.date_range("2024-10-01", "2026-11-06", freq="D")
    day64 = np.asarray([d.strftime("%Y-%m-%d") for d in days], dtype="datetime64[D]")
    desc = np.zeros((len(days), len(hero_ids) + 4), dtype=np.float32)
    changed = c[c["hero_id"].isin(hidx)].copy()

    for i, d in enumerate(day64):
        active = changed[changed["date"] <= pd.Timestamp(d)]
        if not len(active):
            continue
        # latest change per hero
        last = active.sort_values("date").groupby("hero_id").tail(1)
        recent = active[active["date"] > pd.Timestamp(d) - pd.Timedelta(days=30)]
        for row in last.itertuples(index=False):
            hid = int(row.hero_id)
            j = hidx.get(hid)
            if j is None:
                continue
            age = (d - np.datetime64(row.date.strftime("%Y-%m-%d"))).astype(int)
            if age > 60:
                continue
            direction = float(row.direction)
            mag = min(1.0, 0.5 + 0.15 * float(row.changes or 0))
            desc[i, j] = direction * mag * float(np.exp(-age / 60.0))
        buffed = recent[recent["direction"] > 0]
        nerfed = recent[recent["direction"] < 0]
        desc[i, -4] = min(len(buffed) / 10.0, 1.0)
        desc[i, -3] = min(len(nerfed) / 10.0, 1.0)
        desc[i, -2] = min(len(recent) / 30.0, 1.0)
        desc[i, -1] = min(float(np.abs(desc[i, : len(hero_ids)]).max()), 1.0)

    np.savez(
        OUT,
        dates=np.asarray([d.strftime("%Y-%m-%d") for d in days]),
        hero_ids=np.asarray(hero_ids, dtype=np.int64),
        descriptors=desc,
    )
    report = {
        "days": len(days),
        "hero_slots": len(hero_ids),
        "descriptor_dim": int(desc.shape[1]),
        "nonzero_days": int((np.abs(desc).sum(axis=1) > 0).sum()),
        "max_abs": float(np.abs(desc).max()),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[patch-desc] wrote {OUT}")


if __name__ == "__main__":
    main()
