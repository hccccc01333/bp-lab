"""Apply the global version-family cutoff to the rework-aware variants.

The cutoff (2025-09-25, V10x -> V11x) is derived from the ``version`` field of
the tianyuan adjustment history and is configurable in
``kplbp.data.hero_reworks.GLOBAL_VERSION_CUTOFF``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from kplbp.data.hero_reworks import GLOBAL_VERSION_CUTOFF, REWORK_DIR, apply_global_cutoff

SOURCES = {
    "global": "data/processed/games.parquet",
    "global_strict_b": REWORK_DIR / "games_valid_tier_b.parquet",
    "global_hero_b": REWORK_DIR / "games_hero_b.parquet",
    "global_soft_b": REWORK_DIR / "games_soft_b.parquet",
    "global_hero_soft_b": REWORK_DIR / "games_hero_soft_b.parquet",
}


def main() -> int:
    print(f"[global] cutoff = {GLOBAL_VERSION_CUTOFF.date()}")
    for name, path in SOURCES.items():
        games = pd.read_parquet(path)
        kept = apply_global_cutoff(games)
        out = REWORK_DIR / f"games_{name}.parquet"
        kept.to_parquet(out, index=False)
        five = kept[kept.ban_count == 5]
        print(
            f"[global] {name}: {len(kept)} games, 5-ban={len(five)}, "
            f"train_pre2026={len(five[five.date < '2026-01-01'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
