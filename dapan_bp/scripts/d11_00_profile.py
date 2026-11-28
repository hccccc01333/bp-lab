# -*- coding: utf-8 -*-
"""D11 step 0: profile parquet schemas & basic distributions (read-only)."""
import os
import pandas as pd
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "dapan_bp" / "data" / "processed"
for fn in ["player_bp_peak.parquet", "peak_bp_fresh.parquet", "dapan_prior.parquet"]:
    p = os.path.join(BASE, fn)
    d = pd.read_parquet(p)
    print("="*80)
    print(fn, "rows=", len(d), "cols=", len(d.columns), "MB=", round(os.path.getsize(p)/1e6,2))
    print("dtypes:")
    print(d.dtypes.to_string())
    print("head 3:")
    print(d.head(3).to_string())
