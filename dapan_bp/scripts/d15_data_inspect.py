# -*- coding: utf-8 -*-
"""D15 helper: read-only schema/sample inspection of dapan_bp data sources.
No KPL-side writes. Prints compact digest to stdout (scratch, no artifacts).
"""
from __future__ import annotations
import os
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "dapan_bp" / "data" / "processed"
KB = ROOT / "dapan_bp" / "data" / "kb"

FILES = {
    "games": os.path.join(BASE, "games.parquet"),
    "dapan_prior": os.path.join(BASE, "dapan_prior.parquet"),
    "dapan_prior_20261105": os.path.join(BASE, "dapan_prior_20261105.parquet"),
    "peak_fresh": os.path.join(BASE, "peak_bp_fresh.parquet"),
    "hero_roles": os.path.join(KB, "hero_roles_133.csv"),
    "hero_lanes": os.path.join(KB, "hero_lanes_143.csv"),
    "hero_relations": os.path.join(KB, "hero_relations_official.csv"),
}

for tag, path in FILES.items():
    print("=" * 70)
    print(tag, os.path.basename(path), "bytes=", os.path.getsize(path))
    try:
        if path.endswith(".parquet"):
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        print("shape:", df.shape)
        print("columns:", list(df.columns))
        print("dtypes:\n", df.dtypes.to_string())
        with pd.option_context("display.max_columns", 30, "display.width", 220):
            print(df.head(3).to_string())
    except Exception as e:
        print("ERR", repr(e))
