# -*- coding: utf-8 -*-
"""D10 one-off data schema inspection (scratch). Read-only."""
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

B = ROOT / "dapan_bp" / "data" / "processed"
for fn in ["player_bp_peak.parquet", "peak_bp_fresh.parquet", "dapan_prior.parquet",
           "games.parquet", "heroes.parquet"]:
    d = pd.read_parquet(B + "\\" + fn)
    print("=" * 78)
    print(fn, d.shape)
    print("COLS:", list(d.columns))
    print("DTYPES:")
    print(d.dtypes.to_string())
    print("HEAD:")
    print(d.head(2).to_string())
