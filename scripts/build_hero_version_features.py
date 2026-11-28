"""Build point-in-time hero balance/version features from Camp change history.

For each calendar day and hero:
  * days since the hero's last balance change (normalized)
  * direction of the last change (+1 buff, -1 nerf, 0 adjust)
  * number of changes in the previous 60 days
  * days since the latest global patch across all heroes
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/external/camp_hero_versions"
OUT = ROOT / "data/processed/hero_version_features.npz"
CHANGES = ROOT / "data/processed/hero_version_changes.parquet"
REPORT = ROOT / "reports/hero_versions_summary.json"


def direction(label: str) -> int:
    label = str(label or "")
    if any(k in label for k in ("增强", "加强", "提升", "升级")):
        return 1
    if any(k in label for k in ("削弱", "降温", "下调")):
        return -1
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--start", default="2024-10-01")
    ap.add_argument("--end", default="2026-10-28")
    args = ap.parse_args()

    spec = json.loads((ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))
    hero_ids = [int(x) for x in spec["hero_ids"]]
    rows = []
    for hid in hero_ids:
        path = args.raw / f"{hid}.json"
        if not path.exists():
            continue
        for item in json.loads(path.read_text(encoding="utf-8")):
            t = str(item.get("modifyTime") or "")
            if len(t) < 10:
                continue
            rows.append(
                {
                    "hero_id": hid,
                    "date": t[:10],
                    "version": str(item.get("version") or ""),
                    "label": str(item.get("modifyLabel") or ""),
                    "direction": direction(str(item.get("modifyLabel") or "")),
                    "content": str(item.get("content") or ""),
                    "changes": len(item.get("skillList") or []) + len(item.get("other") or []),
                }
            )
    changes = pd.DataFrame(rows).sort_values(["date", "hero_id"])
    changes.to_parquet(CHANGES, index=False)
    all_dates = sorted(changes["date"].unique())
    patch_dates = np.asarray(all_dates, dtype="datetime64[D]")

    days = pd.date_range(args.start, args.end, freq="D")
    day_str = [d.strftime("%Y-%m-%d") for d in days]
    day64 = np.asarray(day_str, dtype="datetime64[D]")
    # global patch age
    global_age = np.full(len(days), 1.0, dtype=np.float32)
    for i, d in enumerate(day64):
        prior = patch_dates[patch_dates <= d]
        if len(prior):
            global_age[i] = min(float((d - prior[-1]).astype(int)) / 90.0, 1.0)

    feats = np.zeros((len(days), len(hero_ids), 4), dtype=np.float32)
    for j, hid in enumerate(hero_ids):
        h = changes[changes["hero_id"] == hid].copy()
        if not len(h):
            continue
        hd = np.asarray(h["date"].tolist(), dtype="datetime64[D]")
        hdir = h["direction"].to_numpy(dtype=np.float32)
        for i, d in enumerate(day64):
            prior = np.where(hd <= d)[0]
            if not len(prior):
                feats[i, j, 0] = 1.0
                feats[i, j, 3] = global_age[i]
                continue
            last = prior[-1]
            feats[i, j, 0] = min(float((d - hd[last]).astype(int)) / 365.0, 1.0)
            feats[i, j, 1] = hdir[last]
            window = np.where((hd > d - np.timedelta64(60, "D")) & (hd <= d))[0]
            feats[i, j, 2] = min(len(window) / 3.0, 1.0)
            feats[i, j, 3] = global_age[i]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT,
        dates=np.asarray(day_str),
        hero_ids=np.asarray(hero_ids, dtype=np.int64),
        features=feats,
    )
    report = {
        "heroes": int(changes["hero_id"].nunique()),
        "changes": int(len(changes)),
        "date_min": str(changes["date"].min()),
        "date_max": str(changes["date"].max()),
        "labels": changes["label"].value_counts().to_dict(),
        "global_patch_days": len(all_dates),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[hero-version] wrote {OUT}")


if __name__ == "__main__":
    main()
