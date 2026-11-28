"""Unit checks for decision-time knowledge retrieval (no LLM/network)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.env.draft import DraftState, HeroTable  # noqa: E402
from kplbp.knowledge import DesignIntentKnowledge  # noqa: E402


def state_with(blue_picks, step=6):
    n = 133
    table = HeroTable(hero_ids=tuple(range(100, 100 + n)),
                      names=tuple(str(h) for h in range(100, 100 + n)),
                      meta_pick_rate=np.zeros(n), meta_ban_rate=np.zeros(n),
                      role_onehot=np.zeros((n, 6)))
    s = DraftState(hero_table=table, rules_ban_count=5)
    s.blue_picks = list(blue_picks)
    s.step = step
    return s


def main() -> None:
    kb = DesignIntentKnowledge(ROOT / "data/kb/hero_relation_decision_priors_v1.jsonl")
    state = state_with([105, 169])
    c141 = kb.retrieve(state, 141, limit=6)
    assert any(c.id == "official_105_countered_by_2_141" and c.role == "counter"
               for c in c141), [c.id for c in c141]
    c156 = kb.retrieve(state, 156, limit=6)
    assert any(c.id == "official_105_counters_1_156" and c.role == "countered"
               for c in c156), [c.id for c in c156]
    assert any(c.id == "official_169_counters_2_156" and c.role == "countered"
               for c in c156), [c.id for c in c156]
    assert all(c.empirical_effect_pp is None for c in c141 + c156)
    memo = kb.memo(141, c141, state)
    assert "非胜率数字" in memo and "boundary" in memo
    print("[ok] retrieval roles, reciprocity, epistemic guardrails, memo")


if __name__ == "__main__":
    main()
