# -*- coding: utf-8 -*-
"""D9 scratch probe: print schemas / sample values of all source data (read-only)."""
import os, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "dapan_bp" / "data" / "processed"
KB = ROOT / "dapan_bp" / "data" / "kb"

for f in ["hero_roles_133.csv", "hero_lanes_143.csv", "hero_lao_133.csv",
          "hero_relations_official.csv"]:
    p = os.path.join(KB, f)
    d = pd.read_csv(p)
    print("=" * 70)
    print(f, "shape", d.shape)
    print("cols:", list(d.columns))
    print(d.head(4).to_string())

for f in ["games.parquet", "player_bp_peak.parquet", "peak_bp_fresh.parquet",
          "heroes.parquet"]:
    p = os.path.join(BASE, f)
    d = pd.read_parquet(p)
    print("=" * 70)
    print(f, "shape", d.shape)
    print("cols:", list(d.columns))
    print(d.head(3).to_string())
