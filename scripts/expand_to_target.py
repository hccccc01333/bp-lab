"""Run slow player-BP batches until the dataset reaches a target size.

Each round:
  * scrape_camp_batch (20 new-player attempts, 6s/request, checkpointed)
  * build_player_bp_dataset
  * read reports/player_bp_validation.json and check game count

Stops at target, after max-rounds, or after two consecutive no-growth rounds
(e.g. token expired / no public players left).

Usage:
    python scripts/expand_to_target.py --target 300 --max-rounds 20 --sleep 6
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
    print("[expand] $", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=False)


def current_games() -> int:
    if not REPORT.exists():
        return 0
    try:
        return int(json.loads(REPORT.read_text(encoding="utf-8")).get("games", 0))
    except Exception:
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=300)
    parser.add_argument("--max-rounds", type=int, default=20)
    parser.add_argument("--attempts", type=int, default=20)
    parser.add_argument("--sleep", type=float, default=6.0)
    args = parser.parse_args()

    prev = current_games()
    print(f"[expand] target={args.target} start_games={prev}", flush=True)
    no_growth = 0
    for round_no in range(1, args.max_rounds + 1):
        print(f"[expand] round {round_no}/{args.max_rounds} start_games={prev}", flush=True)
        run(
            [
                "-I",
                "scripts/scrape_camp_batch.py",
                "--max-players",
                "200",
                "--max-attempts",
                str(args.attempts),
                "--max-games-per-player",
                "2",
                "--max-detail-attempts",
                "3",
                "--sleep",
                str(args.sleep),
            ]
        )
        run(["-I", "scripts/build_player_bp_dataset.py"])
        cur = current_games()
        print(f"[expand] round {round_no} end_games={cur}", flush=True)
        if cur >= args.target:
            print(f"[expand] reached target {args.target}", flush=True)
            break
        if cur <= prev:
            no_growth += 1
        else:
            no_growth = 0
        if no_growth >= 2:
            print("[expand] no growth for 2 rounds; stopping", flush=True)
            break
        prev = cur
    print(f"[expand] done at games={current_games()}", flush=True)


if __name__ == "__main__":
    main()
