# D3 exploration: inspect parquet schemas / samples / basic structure
# Read-only on source data; writes nothing.
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "dapan_bp" / "data" / "processed"

for f in ["games.parquet", "peak_bp_fresh.parquet", "player_bp_peak.parquet",
          "heroes.parquet", "dapan_prior.parquet"]:
    df = pd.read_parquet(BASE + "\\" + f)
    print("=" * 78)
    print(f, df.shape)
    print(df.dtypes.to_string())
    print("-- head 3 --")
    print(df.head(3).to_string())
    print()
