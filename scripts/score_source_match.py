"""Convert a source-project match battle into bp.json and score it.

Example:
    python scripts/score_source_match.py \
      --match-file "${KPL_SOURCE_ROOT}/data/history/20260004/matches/2026110601.json" \
      --game-seq 3 \
      --sealed runs/shadow/2026110601_g3_wbblue/sealed.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-file", type=Path, required=True)
    parser.add_argument("--game-seq", type=int, default=3)
    parser.add_argument("--sealed", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    payload = json.loads(args.match_file.read_text(encoding="utf-8"))
    battle = next((b for b in payload.get("battles", []) if int(b.get("battle_seq", 0)) == args.game_seq), None)
    if battle is None:
        raise SystemExit(f"game seq {args.game_seq} not found; available={[b.get('battle_seq') for b in payload.get('battles', [])]}")
    match = payload.get("match") or {}
    actions = []
    for item in battle.get("bp_list") or []:
        actions.append(
            {
                "side": "blue" if int(item.get("camp")) == 1 else "red",
                "kind": "pick" if int(item.get("is_ban_or_pick")) == 1 else "ban",
                "hero_id": int(item["hero_id"]),
            }
        )
    out = args.out or (ROOT / "runs" / "shadow" / args.sealed.parent.name / f"bp_game{args.game_seq}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"actions": actions}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[source] match={match.get('match_id')} game={args.game_seq} "
        f"camp1={battle.get('camp1', {}).get('team_name')} camp2={battle.get('camp2', {}).get('team_name')} "
        f"win_camp={battle.get('win_camp')} actions={len(actions)}"
    )
    subprocess.run(
        [sys.executable, "-I", "scripts/score_shadow.py", "--sealed", str(args.sealed), "--bp-json", str(out)],
        cwd=ROOT,
        check=False,
    )


if __name__ == "__main__":
    main()
