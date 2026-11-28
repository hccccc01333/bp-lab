"""Poll a source-project match file and score a game when its BP is complete."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-file", type=Path, required=True)
    parser.add_argument("--game-seq", type=int, required=True)
    parser.add_argument("--sealed", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=20.0)
    parser.add_argument("--timeout", type=float, default=3600.0)
    args = parser.parse_args()

    started = time.time()
    while time.time() - started < args.timeout:
        try:
            payload = json.loads(args.match_file.read_text(encoding="utf-8"))
            battle = next(
                (b for b in payload.get("battles", []) if int(b.get("battle_seq", 0)) == args.game_seq),
                None,
            )
            if battle and len(battle.get("bp_list") or []) >= 20:
                print(f"[watch] game {args.game_seq} BP complete; scoring...", flush=True)
                subprocess.run(
                    [
                        sys.executable, "-I", "scripts/score_source_match.py",
                        "--match-file", str(args.match_file),
                        "--game-seq", str(args.game_seq),
                        "--sealed", str(args.sealed),
                    ],
                    cwd=ROOT,
                    check=False,
                )
                return
        except Exception as exc:
            print(f"[watch] read error: {exc}", flush=True)
        print(f"[watch] waiting for game {args.game_seq}...", flush=True)
        time.sleep(max(5.0, args.interval))
    print("[watch] timeout; BP not found", flush=True)


if __name__ == "__main__":
    main()
