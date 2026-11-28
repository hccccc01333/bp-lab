"""Collect recent public games WITH full 10-hero lineups from Tianyuan Zhiyi.

Rationale
---------
``/api/match/find`` cannot query 4-5 hero lineups (returns 0 matches), so a
literal "what happened to this exact 10-hero comp with one hero swapped"
counterfactual cannot be fetched by a single API call.  This script instead:

1. issues many cheap 1v1 ``find`` queries for popular (hero, lane) pairs;
2. collects the returned game IDs (up to 50 each);
3. fetches ``/api/match/detail`` for each unique ID to obtain the full lineups.

The resulting table is used by ``scripts/match_counterfactual_games.py`` to
search locally for original / swapped lineups.

Outputs
-------
data/processed/tyzy_public_games.parquet
    game_id, date, mode, camp1_heroes, camp2_heroes, winner_camp

Usage
-----
    python scripts/scrape_tyzy_games.py --queries 40 --max-games 600
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from kplbp.data.tyzy import TyzyClient  # noqa: E402
from kplbp.paths import PROCESSED_DIR  # noqa: E402

PAIR_STATS = PROCESSED_DIR / "tyzy_pair_stats.parquet"
OUT = PROCESSED_DIR / "tyzy_public_games.parquet"


def popular_slots(n: int) -> list[tuple[int, int]]:
    stats = pd.read_parquet(PAIR_STATS)
    stats = stats[stats["relation"] == "matchup"]
    g = stats.groupby(["hero_id", "position"])["n_matches"].sum().reset_index()
    g = g.sort_values("n_matches", ascending=False)
    return [(int(r.hero_id), int(r.position)) for r in g.head(n).itertuples()]


def collect_ids(client: TyzyClient, slots: list[tuple[int, int]], per_query: int) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for i in range(0, len(slots) - 1, 2):
        (h1, p1), (h2, p2) = slots[i], slots[i + 1]
        data = client.find({p1: h1}, {p2: h2})
        for m in data.get("matchIds") or []:
            gid = str(m.get("id") or "")
            if gid and gid not in seen:
                seen.add(gid)
                ids.append(gid)
        if len(ids) >= per_query * len(slots):
            break
    return ids


def parse_detail(d: dict) -> dict | None:
    perf = d.get("playerPerformances") or {}
    c1, c2 = perf.get("camp1") or [], perf.get("camp2") or []
    if len(c1) != 5 or len(c2) != 5:
        return None
    heroes1 = [int(p["hero"]["id"]) for p in c1]
    heroes2 = [int(p["hero"]["id"]) for p in c2]
    summary = d.get("teamSummary") or {}
    r1 = str((summary.get("camp1") or {}).get("resultText") or "")
    winner = 1 if "胜利" in r1 else (2 if "失败" in r1 else 0)
    display = d.get("matchDisplayInfo") or {}
    return {
        "game_id": str(d.get("gameId") or ""),
        "date": str(display.get("dateTime") or ""),
        "mode": str(display.get("type") or ""),
        "camp1_heroes": heroes1,
        "camp2_heroes": heroes2,
        "winner_camp": winner,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queries", type=int, default=40)
    ap.add_argument("--max-games", type=int, default=600)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    client = TyzyClient()
    slots = popular_slots(args.queries)
    print(f"[games] popular slots: {slots[:6]} ...", flush=True)
    ids = collect_ids(client, slots, per_query=50)
    print(f"[games] collected {len(ids)} unique game ids", flush=True)
    ids = ids[: args.max_games]

    rows = []
    for gid in tqdm(ids, desc="[games] details"):
        try:
            d = client.detail(gid)
        except Exception as exc:
            print(f"[games] detail failed {gid}: {exc}", flush=True)
            continue
        row = parse_detail(d)
        if row:
            rows.append(row)
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"[games] wrote {args.out} ({len(df)} games)", flush=True)
    if not df.empty:
        print(df[["mode", "winner_camp"]].head().to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
