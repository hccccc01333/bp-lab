"""Incremental refresh of 2000-2500 peak player BP records.

Re-fetches players whose last attempt is older than ``--min-refresh-hours``,
appends only new battle keys, rebuilds the dataset, and prints the time range.

Usage:
    python scripts/update_player_bp.py --max-players 20 --sleep 8
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "player_bp_validation.json"


def run(args: list[str]) -> None:
    print("[player]", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-I", *args], cwd=ROOT, check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-players", type=int, default=20)
    parser.add_argument("--max-attempts", type=int, default=20)
    parser.add_argument("--games-per-player", type=int, default=2)
    parser.add_argument("--detail-attempts", type=int, default=2)
    parser.add_argument("--sleep", type=float, default=8.0)
    parser.add_argument("--min-refresh-hours", type=float, default=144.0)
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--no-peak", action="store_true", help="skip refreshing the 4x7 yesterday leaderboard")
    parser.add_argument("--peak-sleep", type=float, default=0.6)
    args = parser.parse_args()

    if not args.no_peak:
        run([
            "scripts/scrape_camp_peak.py",
            "--area-types", "1", "2", "3", "4",
            "--branch-types", "1", "2", "3", "4", "5", "6", "7",
            "--rank-date-types", "1",
            "--sleep", str(args.peak_sleep),
        ])
    run([
        "scripts/scrape_camp_batch.py",
        "--max-players", str(args.max_players),
        "--max-attempts", str(args.max_attempts),
        "--max-games-per-player", str(args.games_per_player),
        "--max-detail-attempts", str(args.detail_attempts),
        "--sleep", str(args.sleep),
        "--refresh-existing",
        "--min-refresh-hours", str(args.min_refresh_hours),
    ])
    if not args.no_build:
        run(["scripts/build_player_bp_dataset.py"])
    if REPORT.exists():
        d = json.loads(REPORT.read_text(encoding="utf-8"))
        print(json.dumps({
            "games": d.get("games"),
            "players": d.get("players"),
            "battle_time_min": d.get("battle_time_min"),
            "battle_time_max": d.get("battle_time_max"),
            "validation_issues": len(d.get("validation_issues") or {}),
        }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
