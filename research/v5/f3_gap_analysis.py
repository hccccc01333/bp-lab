"""Where does A05 fail by intent type?  Direct evidence of expert-information gap.

No training -- just group the 86 labeled hands by rule-derived intent_type and
measure A05's Top-3 hit rate per group.  If expert-heavy intents (deception,
combo_break, gap_fill, carry_priority) have LOW A05 hit, that is where expert
reasoning could add information A05 lacks.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.v5.frozen_a05 import FrozenA05
from research.v5.intent_labels import load_labeled
from research.v5.rebuild_expert_series import rebuild

REPORT = Path("reports/v5_intent_gap.md")


def main():
    tasks = rebuild()
    by_step = {(t.game_index, t.hand_index): t for t in tasks}
    labeled = load_labeled()
    a05 = FrozenA05()

    groups = defaultdict(list)
    for c in labeled:
        t = by_step.get((c["game"], c["step"]))
        if t is None:
            continue
        z = a05.raw_logits(t)
        mask = np.asarray(t.legal_mask, dtype=bool)
        order = [int(i) for i in np.argsort(-np.where(mask, z, -np.inf)) if mask[i]]
        rank = order.index(t.expert_index) + 1
        hit1 = int(rank == 1)
        hit3 = int(rank <= 3)
        # also record WHERE A05 put the coach action
        groups[c["intent_type"]].append((hit1, hit3, rank))

    print("intent_type          n   top1   top3   mean_rank")
    rows = []
    for lab, vals in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        n = len(vals)
        t1 = sum(v[0] for v in vals) / n
        t3 = sum(v[1] for v in vals) / n
        mr = np.mean([v[2] for v in vals])
        print(f"{lab:20s} {n:3d}  {t1:.3f}  {t3:.3f}  {mr:5.1f}")
        rows.append({"intent_type": lab, "n": n, "top1": round(t1, 3),
                     "top3": round(t3, 3), "mean_rank": round(float(mr), 1)})

    overall_t3 = sum(v[1] for vals in groups.values() for v in vals) / sum(len(v) for v in groups.values())
    print(f"overall top3: {overall_t3:.3f}")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "development set, 86 labeled hands, intent types rule-derived",
        "overall_a05_top3": round(overall_t3, 3),
        "by_intent": rows,
        "interpretation": "low top3 on expert-heavy intents = candidate gap for expert reasoning",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
