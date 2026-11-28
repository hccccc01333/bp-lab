"""Convert 2026-11 chronological BP archives into the benchmark games schema.

Source (read-only):
    D:/AI数据分析/项目作品集/02-KPL实时胜率预测系统/data/history/20260004/matches/202611*.json

Those archives contain ``bp_list`` in true chronological order, with
``camp`` (1/2), ``is_ban_or_pick`` (0=ban, 1=pick), ``hero_id`` and
``position``.  The order is exactly ``build_sequence(5)``:
    ban B R B R | pick B R R B B R | ban R B R B R B | pick R B B R
We keep that order verbatim in the per-side hero lists, so TaskBuilder's
queue-front pop reproduces the real coach actions -- NOT reconstructed slots.

Output: data/processed/games_nov_2026.parquet and a combined
data/processed/games_with_nov.parquet (historical + forward), leaving the
original games.parquet untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = Path("<external-winrate-project>/data/history/20260004/matches")
HIST = ROOT / "data/processed/games.parquet"
OUT_NOV = ROOT / "data/processed/games_nov_2026.parquet"
OUT_ALL = ROOT / "data/processed/games_with_nov.parquet"

EXPECTED_ACTION_PATTERN = (0, 0, 0, 0, 1, 1, 1, 1, 1, 1,
                           0, 0, 0, 0, 0, 0, 1, 1, 1, 1)


def _rows() -> tuple[list[dict], dict]:
    rows: list[dict] = []
    stats = {"matches": 0, "battles": 0, "skipped_pattern": 0, "skipped_heroes": 0}
    heroes = set(int(h) for h in pd.read_parquet(ROOT / "data/processed/heroes.parquet")["hero_id"])
    for path in sorted(SRC.glob("202611*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        m = payload["match"]
        if str(m.get("status")) != "2":
            continue
        stats["matches"] += 1
        team1, team2 = str(m["camp1"]["team_id"]), str(m["camp2"]["team_id"])
        match_win = int(m["win_camp"])
        score1 = score2 = 0
        for b in payload["battles"]:
            if int(b.get("status", 0)) != 2:
                continue
            bp = b.get("bp_list") or []
            pattern = tuple(int(x["is_ban_or_pick"]) for x in bp)
            if pattern != EXPECTED_ACTION_PATTERN:
                stats["skipped_pattern"] += 1
                continue
            picks: dict[int, list[int]] = {1: [], 2: []}
            bans: dict[int, list[int]] = {1: [], 2: []}
            for x in bp:
                hid = int(x["hero_id"])
                if hid not in heroes:
                    stats["skipped_heroes"] += 1
                    break
                (picks if int(x["is_ban_or_pick"]) == 1 else bans)[int(x["camp"])].append(hid)
            else:
                # In this archive camp1 is ALWAYS blue and camp2 red: the
                # bp_list camp sequence matches build_sequence(5) only under
                # that mapping (e.g. picks B,R,R,B,B,R).
                blue_camp, red_camp = 1, 2
                blue_id, red_id = str(b["camp1"]["team_id"]), str(b["camp2"]["team_id"])
                blue_is_team1 = int(blue_id == team1)
                battle_win = int(b["win_camp"])
                n = int(b["battle_seq"])
                date = pd.Timestamp(str(m["start_time"]))
                rows.append({
                    "battle_id": str(b["battle_id"]),
                    "match_id": str(m["match_id"]),
                    "date": date,
                    "year": date.year,
                    "league_id": str(m["league_id"]),
                    "stage": str(m.get("match_desc") or ""),
                    "bo": int(m["bo"]),
                    "game_no": n,
                    "game_index": n - 1,
                    "series_score1_before": score1,
                    "series_score2_before": score2,
                    "series_score_blue_before": score1 if blue_is_team1 else score2,
                    "series_score_red_before": score2 if blue_is_team1 else score1,
                    "prev_game_win1": None if n == 1 else int(score1 > score2),
                    "team1_id": team1, "team2_id": team2,
                    "team1": str(m["camp1"].get("team_abbreviation") or ""),
                    "team2": str(m["camp2"].get("team_abbreviation") or ""),
                    "team1_win": int(match_win == 1),
                    "blue_win": int(battle_win == 1),
                    "blue_is_team1": blue_is_team1,
                    "blue_team_id": blue_id, "red_team_id": red_id,
                    "blue_team": str(b["camp1"].get("team_abbreviation") or ""),
                    "red_team": str(b["camp2"].get("team_abbreviation") or ""),
                    "first_pick_team1": int(bool(picks[1])),
                    "last_pick_team1": int(bp[-1]["camp"] == 1 and int(bp[-1]["is_ban_or_pick"]) == 1),
                    "blue_has_first_pick": int(bp[4]["camp"] == blue_camp),
                    "ban_count": 5,
                    "picks_blue": picks[blue_camp], "picks_red": picks[red_camp],
                    "picks_blue_names": [], "picks_red_names": [],
                    "bans_blue": bans[blue_camp], "bans_red": bans[red_camp],
                    "bans_blue_names": [], "bans_red_names": [],
                    "winner_id": blue_id if battle_win == 1 else red_id,
                    "elo1_pre": np.nan, "elo2_pre": np.nan, "elo_diff": np.nan,
                    "games_team1_wins": score1, "games_team2_wins": score2,
                    "decided_on_game7": int(int(m["bo"]) == 7 and n == 7),
                    "elo_blue": np.nan, "elo_red": np.nan, "elo_diff_blue": np.nan,
                    "blue_is_favorite": 0,
                })
                stats["battles"] += 1
            if battle_win == 1:
                score1 += 1
            else:
                score2 += 1
    return rows, stats


def main() -> None:
    rows, stats = _rows()
    hist = pd.read_parquet(HIST)
    nov = pd.DataFrame(rows)
    missing = [c for c in hist.columns if c not in nov.columns]
    extra = [c for c in nov.columns if c not in hist.columns]
    if missing or extra:
        raise SystemExit(f"schema mismatch: missing={missing} extra={extra}")
    nov = nov[hist.columns]
    nov.to_parquet(OUT_NOV, index=False)
    pd.concat([hist, nov], ignore_index=True).to_parquet(OUT_ALL, index=False)
    print(f"stats={stats}")
    print(f"nov={len(nov)} date={nov.date.min()}..{nov.date.max()}")
    print(f"wrote {OUT_NOV.relative_to(ROOT)} and {OUT_ALL.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
