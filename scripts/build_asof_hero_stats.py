"""Build versioned (as-of) hero capability vectors from raw match records.

Unlike the static 133x19 knowledge-base bits, these vectors are computed from
games *strictly before* each decision date, so they follow patch/role drift.

For every date d and hero h we aggregate a trailing 90-day window:

    dim 0  hurt_to_hero_total_rate   (damage share)
    dim 1  participation_rate
    dim 2  log1p(gold)
    dim 3  log((kills + assists + 1) / (deaths + 1))
    dim 4-7  one-hot of the hero's most common position, positions 1..4
             (position 0 is the implicit baseline)

Continuous dims are z-scored across heroes at each date (clipped to +/-3).

Output: runs/asof_hero_stats.pt with keys dates, hero_ids, stats, window_days.
"""

from __future__ import annotations
import os

import argparse
import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

RAW = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
OUT = Path("runs/asof_hero_stats.npz")
WINDOW_DAYS = 90
MIN_GAMES = 3


def load_player_games(path: Path, start: str):
    """Return list of (date, hero_id, [dmg, part, log_gold, log_kda, pos])."""
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            d = str(r.get("date", ""))[:10]
            if d < start:
                continue
            for key in ("players1", "players2"):
                for p in r.get(key) or []:
                    hid = p.get("hero_id")
                    if hid is None:
                        continue
                    dmg = float(p.get("hurt_to_hero_total_rate") or 0.0)
                    part = float(p.get("participation_rate") or 0.0)
                    gold = float(p.get("gold") or 0.0)
                    k = float(p.get("kill_num") or 0.0)
                    de = float(p.get("death_num") or 0.0)
                    a = float(p.get("assist_num") or 0.0)
                    pos = int(p.get("position") or 0)
                    out.append((d, int(hid), np.asarray(
                        [dmg, part, np.log1p(gold), np.log((k + a + 1) / (de + 1)), pos],
                        dtype=np.float64)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--start", default="2024-10-01", help="warmup start")
    ap.add_argument("--window", type=int, default=WINDOW_DAYS)
    ap.add_argument("--min-games", type=int, default=MIN_GAMES)
    args = ap.parse_args()

    games = load_player_games(args.raw, args.start)
    print(f"[games] player-records={len(games)}", flush=True)

    # daily per-hero aggregates: (sum of 4 stats, position counts, game count)
    daily = defaultdict(lambda: [np.zeros(4), np.zeros(5), 0])
    for d, hid, v in games:
        cell = daily[(d, hid)]
        cell[0] += v[:4]
        cell[1][min(4, max(0, int(v[4])))] += 1
        cell[2] += 1

    all_dates = sorted({d for d, _ in daily})
    hero_ids = sorted({h for _, h in daily})
    hidx = {h: i for i, h in enumerate(hero_ids)}
    n_dates, n_heroes = len(all_dates), len(hero_ids)
    stats = np.zeros((n_dates, n_heroes, 8), dtype=np.float32)

    # per-hero prefix sums over dates, for O(1) window aggregation
    series = {}
    for h in hero_ids:
        ds = sorted(d for d, hh in daily if hh == h)
        sums = np.zeros((len(ds) + 1, 4))
        cnts = np.zeros(len(ds), dtype=int)
        pos_counts = np.zeros((len(ds), 5))
        for j, d in enumerate(ds):
            s4, pos, n = daily[(d, h)]
            sums[j + 1] = sums[j] + s4
            cnts[j] = n
            pos_counts[j] = pos
        series[h] = (ds, sums, cnts, pos_counts)

    for di, d in enumerate(all_dates):
        dt = datetime.strptime(d, "%Y-%m-%d").date()
        lo = (dt - timedelta(days=args.window)).isoformat()
        mat = []
        for h in hero_ids:
            ds, sums, cnts, pos_counts = series[h]
            right = np.searchsorted(ds, d, side="left")
            left = np.searchsorted(ds, lo, side="left")
            if right - left < args.min_games:
                mat.append(np.zeros(8))
                continue
            n = cnts[left:right].sum()
            mean4 = (sums[right] - sums[left]) / n
            pos = pos_counts[left:right].sum(axis=0)
            onehot = np.zeros(4)
            if pos.sum() > 0:
                top = int(pos.argmax())
                if top != 0:
                    onehot[top - 1] = 1.0
            mat.append(np.concatenate([mean4, onehot]))
        mat = np.asarray(mat)
        # z-score continuous dims across heroes with data
        for k in range(4):
            v = mat[:, k]
            good = v != 0
            if good.sum() > 5:
                mu, sd = v[good].mean(), v[good].std()
                if sd > 1e-6:
                    z = np.clip((v - mu) / sd, -3, 3)
                    v[good] = z[good]
        stats[di] = mat.astype(np.float32)
        if di % 100 == 0:
            print(f"[date] {di}/{n_dates} {d}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, dates=np.asarray(all_dates),
                        hero_ids=np.asarray(hero_ids), stats=stats,
                        window_days=np.asarray(args.window))
    print(f"[out] {args.out} shape={stats.shape} dates={n_dates} heroes={n_heroes}",
          flush=True)


if __name__ == "__main__":
    main()
