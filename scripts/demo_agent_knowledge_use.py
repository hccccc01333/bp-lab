"""Demonstrate how the BP agent *uses* design-intent knowledge at decision time.

No product/UI work: this is a core agent trace.  It builds a real draft state,
retrieves the relevant relation cards for a shortlist, and lets the LLM agent
deliberate using those cards (with explicit boundary checks).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.env.draft import DraftState, HeroTable  # noqa: E402
from kplbp.knowledge import DesignIntentKnowledge  # noqa: E402
from kplbp.knowledge_agent import decide  # noqa: E402


def main() -> None:
    caps = pd.read_csv(ROOT / "data/kb/hero_capabilities_133.csv")
    abil = pd.read_csv(ROOT / "data/kb/hero_abilities_official.csv")
    names = dict(zip(abil.hero_id.astype(int), abil.hero_name.astype(str)))
    ids = tuple(int(h) for h in caps.hero_id)
    table = HeroTable(
        hero_ids=ids, names=tuple(names.get(h, str(h)) for h in ids),
        meta_pick_rate=np.zeros(len(ids)), meta_ban_rate=np.zeros(len(ids)),
        role_onehot=np.zeros((len(ids), 6)),
    )
    state = DraftState(hero_table=table, rules_ban_count=5)
    state.blue_bans = [120, 140, 150]
    state.red_bans = [105, 117, 183]
    state.blue_picks = [105, 169]       # 廉颇 + 后羿: both have official relations
    state.step = 6                      # red side's second pick
    assert state.current_action == "pick" and state.current_side == "red"

    kb = DesignIntentKnowledge(
        ROOT / "data/kb/hero_relation_decision_priors_v1.jsonl", names)
    shortlist = [(141, 0.72), (156, 0.66), (183, 0.61), (106, 0.58)]
    trace = {"state": {"side": state.current_side, "action": state.current_action,
                       "blue_picks": state.blue_picks, "red_picks": state.red_picks},
             "shortlist": [], "decision": None}
    for hid, score in shortlist:
        cards = kb.retrieve(state, hid, limit=3)
        trace["shortlist"].append({
            "hero_id": hid, "hero": names.get(hid, str(hid)), "model_score": score,
            "cards": [{"id": c.id, "role": c.role, "other": c.other_name,
                       "mechanism": c.mechanism, "trigger": c.trigger,
                       "boundary": c.boundary} for c in cards],
            "memo": kb.memo(hid, cards, state),
        })
    trace["decision"] = decide(state, shortlist, kb, limit=3)
    out = ROOT / "reports/agent_knowledge_trace.json"
    out.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(trace["decision"], ensure_ascii=False, indent=2))
    print("[out]", out)


if __name__ == "__main__":
    main()
