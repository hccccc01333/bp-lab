"""Scrape Tianyuan Zhiyi lane counter / synergy win-rate tables.

Writes
------
data/processed/tyzy_pair_stats.parquet
    One row per (hero, position, relation, other_position, other_hero):
    ``relation`` is ``matchup`` (opponent) or ``synergy`` (teammate).
data/processed/tyzy_heroes.parquet
    Hero dictionary from the site (id, name).

Usage
-----
    python scripts/scrape_tyzy_stats.py
    python scripts/scrape_tyzy_stats.py --max-heroes 20   # quick smoke test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from kplbp.data.tyzy import NAME_TO_POSITION, POSITION_NAMES, TyzyClient  # noqa: E402
from kplbp.paths import PROCESSED_DIR, ensure_dirs  # noqa: E402


def scrape_pair_stats(client: TyzyClient, max_heroes: int | None = None) -> pd.DataFrame:
    heroes = client.all_heroes()
    if max_heroes:
        heroes = heroes[:max_heroes]
    print(f"[tyzy] {len(heroes)} heroes x {len(POSITION_NAMES)} positions")

    rows: list[dict] = []
    for hero in tqdm(heroes, desc="[tyzy] lane tables"):
        hero_id = int(hero["id"])
        hero_name = str(hero["name"])
        for position in POSITION_NAMES:
            data = client.lane_matchups(hero_id, position)
            if data.get("error"):
                continue
            for relation, key in (("matchup", "lanes"), ("synergy", "synergyLanes")):
                for group in data.get(key) or []:
                    other_position = int(group["position"])
                    for item in group.get("heroes") or []:
                        other_name = str(item["heroName"])
                        rows.append(
                            {
                                "hero_id": hero_id,
                                "hero_name": hero_name,
                                "position": position,
                                "relation": relation,
                                "other_position": other_position,
                                "other_hero_name": other_name,
                                "win_rate": float(item["winRate"]),
                                "n_matches": int(item["totalMatches"]),
                            }
                        )
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No lane statistics were scraped")
    return df


def attach_site_ids(df: pd.DataFrame, client: TyzyClient) -> pd.DataFrame:
    """Resolve other_hero_name -> id using the site hero dictionary."""
    name_to_id = {str(h["name"]): int(h["id"]) for h in client.all_heroes()}
    df["other_hero_id"] = df["other_hero_name"].map(name_to_id)
    # Some names (e.g. special 元流之子 variants) may be duplicated; keep first.
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-heroes", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    client = TyzyClient()

    heroes = client.all_heroes(use_cache=not args.no_cache)
    hero_df = pd.DataFrame(
        [{"hero_id": int(h["id"]), "hero_name": str(h["name"])} for h in heroes]
    )
    hero_path = PROCESSED_DIR / "tyzy_heroes.parquet"
    hero_df.to_parquet(hero_path, index=False)
    print(f"[tyzy] wrote {hero_path} ({len(hero_df)} heroes)")

    df = scrape_pair_stats(client, max_heroes=args.max_heroes)
    df = attach_site_ids(df, client)
    out = PROCESSED_DIR / "tyzy_pair_stats.parquet"
    df.to_parquet(out, index=False)
    print(f"[tyzy] wrote {out} ({len(df):,} rows)")
    print(df.groupby("relation")["n_matches"].describe().to_string())


if __name__ == "__main__":
    main()
