"""Build hero-level (LEGACY) and soft-weighted training variants.

Variants (all based on the conservative tier_b rework classification):
  hero_b      - keep every game, replace stale hero ids with LEGACY (0)
  soft_b      - keep every game, add sample_weight = 1 - 0.5 * n_stale / 17
  hero_soft_b - both treatments applied

The strict whole-game variants are produced by ``analyze_hero_reworks.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from kplbp.data.hero_reworks import REWORK_DIR, stale_heroes

LEGACY_ID = 0
LEGACY_NAME = "LEGACY"
LIST_COLS = ("picks_blue", "picks_red", "bans_blue", "bans_red")
NAME_COLS = ("picks_blue_names", "picks_red_names", "bans_blue_names", "bans_red_names")


def build(games: pd.DataFrame, stale: list[list[int]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n_stale = np.array([len(s) for s in stale])
    weights = 1.0 - 0.5 * n_stale / 17.0

    hero = games.copy()
    soft = games.copy()
    both = games.copy()
    soft["sample_weight"] = weights
    both["sample_weight"] = weights

    for i, (row, stale_ids) in enumerate(zip(games.itertuples(index=False), stale)):
        if not stale_ids:
            continue
        stale_set = set(int(x) for x in stale_ids)
        idx = games.index[i]
        for frame in (hero, both):
            for col, name_col in zip(LIST_COLS, NAME_COLS):
                ids = [int(x) for x in getattr(row, col)]
                names = [str(x) for x in getattr(row, name_col)]
                mask = [int(x) in stale_set for x in ids]
                new_ids = [LEGACY_ID if m else x for x, m in zip(ids, mask)]
                new_names = [LEGACY_NAME if m else n for n, m in zip(names, mask)]
                frame.at[idx, col] = np.array(new_ids, dtype=np.int64)
                frame.at[idx, name_col] = np.array(new_names, dtype=object)
    return hero, soft, both


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=Path, default=Path("data/processed/games.parquet"))
    parser.add_argument("--out-dir", type=Path, default=REWORK_DIR)
    parser.add_argument("--tier", default="tier_b")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    games = pd.read_parquet(args.games)
    from kplbp.data.hero_reworks import load_valid_from

    valid_from = load_valid_from(args.tier, args.out_dir)
    stale = [stale_heroes(row, valid_from) for row in games.itertuples(index=False)]
    hero, soft, both = build(games, stale)
    for name, frame in (("hero_b", hero), ("soft_b", soft), ("hero_soft_b", both)):
        frame.to_parquet(args.out_dir / f"games_{name}.parquet", index=False)
        print(f"[variants] {name}: {len(frame)} games, columns={len(frame.columns)}")
    summary = [
        f"tier={args.tier}",
        f"games={len(games)}",
        f"games_with_stale={sum(1 for s in stale if s)}",
        f"stale_slots={sum(len(s) for s in stale)}",
        f"weight_range={1 - 0.5 * max(len(s) for s in stale) / 17:.3f}..1.0",
    ]
    (args.out_dir / "variants_manifest.txt").write_text("\n".join(summary), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
