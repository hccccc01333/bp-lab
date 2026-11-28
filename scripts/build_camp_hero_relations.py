"""Normalize Camp hero relation data into counter / duo / trio tables.

Input is either a directory of ``<hero_id>.json`` files produced by
``scrape_camp_hero_extra.py`` or a public sample list.  The output contains
hero-level aggregates only; no player identifiers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/camp_hero_relations.parquet"
REPORT = ROOT / "reports/camp_hero_relations.json"


def load_payloads(path: Path) -> list[dict]:
    if path.is_dir():
        out = []
        for f in sorted(path.glob("*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    out.append(d)
            except Exception:
                continue
        return out
    d = json.loads(path.read_text(encoding="utf-8"))
    return d if isinstance(d, list) else [d]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=ROOT / "data/external/camp_hero_extra")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--report", type=Path, default=REPORT)
    args = ap.parse_args()

    rows = []
    payloads = load_payloads(args.raw)
    for data in payloads:
        hid = int(data.get("heroId") or 0)
        for key, kind, src_key, dst_key, w_key in [
            ("kzInfo", "counter", "kzHeroId", "kzParam", "kzParam"),
            ("bkzInfo", "countered", "bkzHeroId", "bkzParam", "bkzParam"),
        ]:
            block = data.get(key) or {}
            for item in block.get("list") or []:
                try:
                    rows.append({
                        "hero_id": hid,
                        "kind": kind,
                        "other_id": int(item[src_key]),
                        "weight": float(item.get(w_key, 0.0)),
                        "show_rate": np.nan,
                        "win_rate": np.nan,
                        "update_time": str(block.get("updateTime", "")),
                    })
                except (KeyError, TypeError, ValueError):
                    continue
        block = data.get("dfInfo") or {}
        for item in block.get("list") or []:
            try:
                rows.append({
                    "hero_id": hid,
                    "kind": "duo",
                    "other_id": int(item["dfHeroId2"]),
                    "weight": np.nan,
                    "show_rate": float(item.get("showRate", 0.0)),
                    "win_rate": float(item.get("winRate", 0.0)),
                    "update_time": str(block.get("updateTime", "")),
                })
            except (KeyError, TypeError, ValueError):
                continue
        block = data.get("tfInfo") or {}
        for item in block.get("list") or []:
            try:
                others = sorted(int(item[k]) for k in ("tfHeroId2", "tfHeroId3"))
                rows.append({
                    "hero_id": hid,
                    "kind": "trio",
                    "other_id": others[0],
                    "other_id2": others[1],
                    "weight": np.nan,
                    "show_rate": float(item.get("showRate", 0.0)),
                    "win_rate": float(item.get("winRate", 0.0)),
                    "update_time": str(block.get("updateTime", "")),
                })
            except (KeyError, TypeError, ValueError):
                continue

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    summary = {
        "heroes": int(df["hero_id"].nunique()) if len(df) else 0,
        "rows": int(len(df)),
        "by_kind": df.groupby("kind").size().to_dict() if len(df) else {},
        "update_times": sorted(df["update_time"].dropna().unique().tolist())[:10] if len(df) else [],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[hero-relations] wrote {args.out}")


if __name__ == "__main__":
    main()
