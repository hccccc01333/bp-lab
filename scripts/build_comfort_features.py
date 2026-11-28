"""Build as-of-date player comfort features from the raw games archive.

One incremental pass over prematch_games_raw.jsonl (sorted by date): for each
player we track their hero usage history BEFORE the current game, then emit
per-game, per-side comfort scalars:

    [mean_mastery, max_mastery, min_mastery]

where mastery = (times this player played this hero before) / (player's total
games before), computed over the 5 players of each side for the heroes they
actually played in this game.  6 features per game (3 blue + 3 red).

Output: data/processed/comfort_features.json keyed "match_id|game_no".
"""

from __future__ import annotations
import os

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

RAW = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
OUT = Path("data/processed/comfort_features.json")


def side_comfort(players: list[dict], hist: dict[str, tuple[Counter, int]]) -> list[float]:
    masteries = []
    for p in players[:5]:
        name = str(p.get("name") or "")
        hid = p.get("hero_id")
        c, total = hist.get(name, (Counter(), 0))
        m = (c.get(int(hid), 0) / total) if total > 0 and hid else 0.0
        masteries.append(m)
    if not masteries:
        return [0.0, 0.0, 0.0]
    return [float(np_mean(masteries)), float(max(masteries)), float(min(masteries))]


def np_mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def main() -> None:
    records = []
    with RAW.open(encoding="utf-8") as fh:
        for line in fh:
            records.append(json.loads(line))
    records.sort(key=lambda g: (str(g.get("date", "")), str(g.get("match_id", "")), int(g.get("game_no", 0))))

    hist: dict[str, tuple[Counter, int]] = {}
    out: dict[str, list[float]] = {}
    n_missing = 0
    for g in records:
        p1, p2 = g.get("players1") or [], g.get("players2") or []
        if not p1 or not p2:
            n_missing += 1
            continue
        # camp 1 is blue; camp1_is_team1 says whether team1 owns camp 1
        blue_players = p1 if bool(g.get("camp1_is_team1")) else p2
        red_players = p2 if bool(g.get("camp1_is_team1")) else p1
        blue = side_comfort(blue_players, hist)
        red = side_comfort(red_players, hist)
        out[f"{g['match_id']}|{int(g.get('game_no', 0))}"] = blue + red
        # update history AFTER scoring this game (as-of semantics)
        for players in (p1, p2):
            for p in players:
                name = str(p.get("name") or "")
                hid = p.get("hero_id")
                if not name or not hid:
                    continue
                c, total = hist.get(name, (Counter(), 0))
                c[int(hid)] += 1
                hist[name] = (c, total + 1)

    OUT.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[comfort] games={len(out)} skipped={n_missing} -> {OUT}")


if __name__ == "__main__":
    main()
