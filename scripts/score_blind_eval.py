"""Score a completed blind-eval sheet.

Reads the answer key (from build_blind_eval.py) and the judge's exported
answers JSON, then reports:

-  judge-pick == coach action rate (can the judge spot the coach's move?)
-  judge-pick == selector top-1 / in selector top-3 rates (preference share)
-  per-kind (ban/pick) breakdown

Run:
    python scripts/score_blind_eval.py --key reports/blind_eval_nov_key.json \
      --answers blind_eval_answers.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("reports/blind_eval_scored.json"))
    args = ap.parse_args()

    key = {k["card"]: k for k in json.loads(args.key.read_text(encoding="utf-8"))}
    answers = {a["card"]: a["choice"] for a in json.loads(args.answers.read_text(encoding="utf-8"))}

    stats = {"all": [0, 0], "ban": [0, 0], "pick": [0, 0]}
    coach_hit = sel_top1 = sel_top3 = answered = 0
    for card, choice in answers.items():
        if choice is None or card not in key:
            continue
        k = key[card]
        answered += 1
        bucket = stats["all"]
        bucket[0] += 1
        bucket[1] += int(choice == k["coach_option"])
        stats[k["kind"]][0] += 1
        stats[k["kind"]][1] += int(choice == k["coach_option"])

    result = {"answered": answered}
    for name, (n, hit) in stats.items():
        if n:
            result[f"judge_matches_coach_{name}"] = hit / n
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[score] wrote {args.out}")


if __name__ == "__main__":
    main()
