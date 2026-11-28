"""Precompute 2-hero combo win rates for 2026 KPL meta heroes.

For each pair (hero A at lane p, hero B at lane q) that actually appears as
teammates in a 2026 KPL game, query::

    GET /api/match/find?camp1Heroes={"p":A,"q":B}&camp2Heroes={}&days=30

``camp1WinRate`` is then P(win | A and B are teammates) in the CURRENT version,
which is the empirical basis for the combo counterfactual.

Outputs
-------
data/processed/tyzy_combo_winrates.parquet
    hero_a, pos_a, hero_b, pos_b, win_rate, n_matches

Usage
-----
    python scripts/scrape_tyzy_combos.py --top-n 30
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from kplbp.data.tyzy import TyzyClient  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, PROCESSED_DIR  # noqa: E402

LEAGUES_2026 = ("20260002", "20260003", "20260004")  # 挑杯 / 夏季赛 / 年总
PAIR_STATS = PROCESSED_DIR / "tyzy_pair_stats.parquet"
OUT = PROCESSED_DIR / "tyzy_combo_winrates.parquet"
ROLE_TO_POS = {"对抗路": 0, "中路": 1, "发育路": 2, "打野": 3, "游走": 4}


def hero_positions(hero_ids: list[int]) -> dict[int, int]:
    roles = dict(zip(pd.read_parquet(HEROES_PARQUET).hero_id, pd.read_parquet(HEROES_PARQUET).role))
    stats = pd.read_parquet(PAIR_STATS)
    prior: dict[int, np.ndarray] = {}
    for (h, p), grp in stats[stats.relation == "matchup"].groupby(["hero_id", "position"]):
        prior.setdefault(int(h), np.zeros(5))[int(p)] = grp.n_matches.sum()
    for h in prior:
        prior[h] /= max(1e-9, prior[h].sum())

    result: dict[int, int] = {}
    for hid in hero_ids:
        scores = np.full(5, 0.05)
        if roles.get(hid) in ROLE_TO_POS:
            scores[ROLE_TO_POS[roles[hid]]] = 1.0
        if hid in prior:
            scores += 0.5 * prior[hid]
        result[int(hid)] = int(np.argmax(scores))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top-n", type=int, default=30)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    games = pd.read_parquet(GAMES_PARQUET)
    games = games[games.league_id.astype(str).isin(LEAGUES_2026)]
    games = games[games.picks_blue.map(lambda x: len(x) == 5) & games.picks_red.map(lambda x: len(x) == 5)]

    picks = Counter(
        int(h)
        for row in games.itertuples(index=False)
        for h in list(row.picks_blue) + list(row.picks_red)
    )
    top_ids = [h for h, _ in picks.most_common(args.top_n)]
    pos = hero_positions(top_ids)
    top_set = set(top_ids)
    print(f"[combo] top heroes={len(top_ids)} position map sample={list(pos.items())[:8]}", flush=True)

    pairs: set[tuple[int, int]] = set()
    for row in games.itertuples(index=False):
        for team in (list(row.picks_blue), list(row.picks_red)):
            team = [int(h) for h in team]
            for i in range(5):
                for j in range(i + 1, 5):
                    a, b = team[i], team[j]
                    if a in top_set and b in top_set and pos[a] != pos[b]:
                        pairs.add(tuple(sorted((a, b))))
    pairs = sorted(pairs)
    print(f"[combo] pairs to query={len(pairs)} eta={len(pairs)*5.2/60:.1f} min", flush=True)

    client = TyzyClient()
    rows = []
    for a, b in tqdm(pairs, desc="[combo] find"):
        data = client.find({pos[a]: a, pos[b]: b}, {})
        rows.append(
            {
                "hero_a": a,
                "pos_a": pos[a],
                "hero_b": b,
                "pos_b": pos[b],
                "win_rate": float(data.get("camp1WinRate") or 0.0),
                "n_matches": int(data.get("totalMatchesFound") or 0),
            }
        )
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"[combo] wrote {args.out} ({len(df)} pairs)", flush=True)
    print(df.n_matches.describe().to_string(), flush=True)


if __name__ == "__main__":
    main()
