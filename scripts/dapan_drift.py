"""Compare two 大盘 prior snapshots and report meta drift.

Usage:
    python scripts/dapan_drift.py \
      --old data/processed/dapan_prior_20261105.parquet \
      --new data/processed/dapan_prior.parquet \
      --out reports/dapan_drift.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SEGMENTS = {"all": "所有段位", "peak": "巅峰赛1350+", "top": "顶端排位", "match": "赛事"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=Path("data/processed/dapan_prior_20261105.parquet"))
    parser.add_argument("--new", type=Path, default=Path("data/processed/dapan_prior.parquet"))
    parser.add_argument("--out", type=Path, default=Path("reports/dapan_drift.json"))
    args = parser.parse_args()

    old = pd.read_parquet(args.old).set_index("hero_id")
    new = pd.read_parquet(args.new).set_index("hero_id")
    common = old.index.intersection(new.index)
    result: dict = {
        "old": str(args.old),
        "new": str(args.new),
        "common_heroes": int(len(common)),
        "segments": {},
    }
    for prefix, label in SEGMENTS.items():
        block = {}
        for metric in ("pick_rate", "ban_rate", "win_rate"):
            col = f"{prefix}_{metric}"
            if col not in old.columns or col not in new.columns:
                continue
            a = old.loc[common, col]
            b = new.loc[common, col]
            mask = a.notna() & b.notna()
            if int(mask.sum()) < 3:
                continue
            block[metric] = {
                "n": int(mask.sum()),
                "spearman": float(spearmanr(a[mask], b[mask]).statistic),
                "mean_old": float(a[mask].mean()),
                "mean_new": float(b[mask].mean()),
            }
        if f"{prefix}_pick_rate" in old.columns and f"{prefix}_pick_rate" in new.columns:
            delta = (new.loc[common, f"{prefix}_pick_rate"] - old.loc[common, f"{prefix}_pick_rate"]).dropna()
            top = delta.sort_values(ascending=False).head(5)
            bottom = delta.sort_values().head(5)
            block["pick_movers"] = {
                "up": [{"hero_id": int(i), "delta": float(v)} for i, v in top.items()],
                "down": [{"hero_id": int(i), "delta": float(v)} for i, v in bottom.items()],
            }
        result["segments"][label] = block

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[drift] wrote {args.out}")


if __name__ == "__main__":
    main()
