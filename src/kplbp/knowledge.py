"""Decision-time retrieval of design-intent hero-relation knowledge.

The knowledge base is NOT a numeric feature (dev7 showed no selector gain).
An agent uses it by *retrieving the relevant mechanism cards for a candidate
in the current draft state*, checking their trigger/boundary against the
visible state, and citing them when explaining or revising a decision.

    kb = DesignIntentKnowledge(path, names)
    cards = kb.retrieve(state, hero_id)
    memo = kb.memo(hero_id, cards, state)

Every card carries an explicit epistemic tag: design intent, not win rate.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .paths import PROJECT_ROOT

DEFAULT_KB = PROJECT_ROOT / "data/kb/hero_relation_decision_priors_v1.jsonl"


@dataclass(frozen=True)
class KnowledgeCard:
    id: str
    role: str                 # counter / countered / duo
    hero_id: int
    other_id: int
    other_name: str
    mechanism: str
    trigger: str
    boundary: str
    causal_chain: str
    evidence_quote: str
    source_url: str
    knowledge_type: str
    empirical_effect_pp: None

    def short(self) -> str:
        return (f"[{self.role}] {self.other_name}：{self.mechanism}；"
                f"触发 {self.trigger}；边界 {self.boundary}")


class DesignIntentKnowledge:
    """Indexed retrieval over the 804 verified decision-prior records."""

    def __init__(self, path: Path | str = DEFAULT_KB,
                 names: dict[int, str] | None = None):
        self.path = Path(path)
        self.names = dict(names or {})
        self.records = [json.loads(l) for l in
                        self.path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self._by_pair: dict[tuple[int, str, int], list[dict]] = {}
        for r in self.records:
            key = (int(r["source_hero_id"]), r["relation"], int(r["other_hero_id"]))
            self._by_pair.setdefault(key, []).append(r)

    def _get(self, a: int, relation: str, b: int) -> list[dict]:
        return self._by_pair.get((int(a), relation, int(b)), [])

    def name(self, hid: int) -> str:
        return self.names.get(int(hid), str(hid))

    @staticmethod
    def _picks(state) -> tuple[str, list[int], list[int], bool]:
        side = state.current_side
        opp = "red" if side == "blue" else "blue"
        return side, [int(h) for h in state.picks(side)], \
            [int(h) for h in state.picks(opp)], state.current_action == "pick"

    def retrieve(self, state, hero_id: int, limit: int = 6) -> list[KnowledgeCard]:
        """Return the most state-relevant design-intent cards for a candidate."""
        _side, own, enemy, is_pick = self._picks(state)
        hero_id = int(hero_id)
        candidates: list[tuple[int, str, dict, int]] = []

        def add(records: Iterable[dict], role: str, matched: int) -> None:
            for r in records:
                if r.get("empirical_effect_pp") is not None:
                    continue  # guardrail: never surface an invented effect size
                candidates.append((matched, role, r, 0))

        if is_pick:
            for b in enemy:
                # official pages store both directions; a card written on b's
                # page as "countered_by c" is still "c counters b".
                add(self._get(hero_id, "counters", b), "counter", 2)
                add(self._get(b, "countered_by", hero_id), "counter", 2)
                add(self._get(b, "counters", hero_id), "countered", 2)
                add(self._get(hero_id, "countered_by", b), "countered", 2)
            for b in own:
                add(self._get(hero_id, "partner", b), "duo", 2)
                add(self._get(b, "partner", hero_id), "duo", 2)
        else:  # ban: stop enemy combo / protect our picks
            for b in own:
                add(self._get(hero_id, "counters", b), "counter", 2)
                add(self._get(b, "countered_by", hero_id), "counter", 2)
            for b in enemy:
                add(self._get(hero_id, "partner", b), "duo", 2)
                add(self._get(b, "partner", hero_id), "duo", 2)
                add(self._get(b, "counters", hero_id), "countered", 1)
                add(self._get(hero_id, "countered_by", b), "countered", 1)

        # Deterministic priority: more matched visible heroes first, then role.
        role_rank = {"counter": 0, "duo": 1, "countered": 2}
        candidates.sort(key=lambda x: (-x[0], role_rank[x[1]], x[2]["id"]))
        out, seen = [], set()
        for _matched, role, r, _ in candidates:
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            other = int(r["other_hero_id"])
            out.append(KnowledgeCard(
                id=r["id"], role=role, hero_id=hero_id, other_id=other,
                other_name=self.name(other), mechanism=r["mechanism"],
                trigger=r["trigger"], boundary=r["boundary"],
                causal_chain=r["causal_chain"],
                evidence_quote=r["evidence_quote"], source_url=r["source_url"],
                knowledge_type=r["knowledge_type"],
                empirical_effect_pp=r.get("empirical_effect_pp")))
            if len(out) >= limit:
                break
        return out

    def memo(self, hero_id: int, cards: list[KnowledgeCard], state) -> str:
        """Compact decision memo an agent can read before committing to a hero."""
        side, own, enemy, is_pick = self._picks(state)
        nm = lambda xs: "、".join(self.name(h) for h in xs) or "—"
        head = (f"候选 {self.name(hero_id)}（设计意图决策先验，非胜率数字）\n"
                f"可见：我方 {nm(own)}；敌方 {nm(enemy)}；当前 {'选' if is_pick else 'ban'}。\n")
        if not cards:
            return head + "材料：当前可见英雄没有直接关联的官方关系条目；不要强行编造机制理由。\n"
        lines = []
        for c in cards:
            lines.append(f"- {c.id}｜{c.role}｜{c.short()}\n"
                         f"  引证：{c.evidence_quote}")
        return head + "\n".join(lines) + \
            "\n注意：以上是官方设计意图+机制解释，不含实测胜率；按 boundary 判断当前局面是否命中。\n"
