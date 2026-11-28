"""Build the canonical games/*.jsonl dataset from already-crawled bp.csv files.

One JSON line per game, matching the format written by the streaming uploader
in scrape_camp_batch.py --stream-upload.

Run:
    python -I scripts/build_peak_bp_dataset.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from game_uploader import game_from_rows, DEFAULT_CLONE, DEFAULT_REPO  # noqa: E402

SRC = ROOT / "data" / "external" / "camp_player"
GAME_KEYS = ["gameSeq", "gameSvr", "relaySvr"]


def run(cmd: list[str], cwd: Path) -> None:
    cp = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=False)
    if cp.returncode != 0:
        raise SystemExit(f"[error] {' '.join(cmd)}: {cp.stdout}{cp.stderr}")


def main() -> None:
    clone = DEFAULT_CLONE.resolve()
    if not (clone / ".git").exists():
        run(["git", "clone", DEFAULT_REPO, str(clone)], cwd=clone.parent)
    games_dir = clone / "games"
    games_dir.mkdir(exist_ok=True)

    files = sorted(SRC.glob("*/bp.csv"))
    print(f"[build] {len(files)} bp.csv files", flush=True)
    total_games = 0
    for f in files:
        uid = f.parent.name
        df = pd.read_csv(f, encoding="utf-8-sig", dtype={"gameSeq": str, "gameSvr": str, "relaySvr": str})
        if df.empty:
            continue
        lines = []
        for _key, g in df.groupby(GAME_KEYS, sort=True, dropna=False):
            rows = g.sort_values("global_order").to_dict("records")
            lines.append(json.dumps(game_from_rows(rows, uid), ensure_ascii=False,
                                    separators=(",", ":")))
            total_games += 1
        (games_dir / f"{uid}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[build] {total_games} games written", flush=True)
    run(["git", "add", "--", "games"], cwd=clone)
    status = run_git_status(clone)
    if not status:
        print("[build] no changes")
        return
    run(["git", "commit", "-m", f"data: build canonical BP dataset ({total_games} games)"], cwd=clone)
    run(["git", "push"], cwd=clone)
    print(f"[build] done: {clone / 'games'}")


def run_git_status(clone: Path) -> str:
    cp = subprocess.run(["git", "status", "--porcelain", "--", "games"],
                        cwd=clone, text=True, capture_output=True, check=True)
    return cp.stdout.strip()


if __name__ == "__main__":
    main()
