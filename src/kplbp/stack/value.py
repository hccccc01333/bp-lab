"""Layer 2 — situation value: lineup advantage, power spikes, win conditions.

EPISTEMIC BOUNDARY
------------------
This is a TRANSPARENT PROXY, not a win-rate model.  The project's pre-registered
value-credibility gate failed (see README and ``docs/value_credibility_protocol.md``):
no component here may be described as "probability of winning".  Outputs are
structural score differences in [-1, 1] plus human-readable condition cards.

The design follows the audit of existing assets: hero priority comes from
``HeroTable`` meta rates, capability/relation knowledge from
:mod:`kplbp.stack.knowledge`, and the series-probability DP from
``env.series_value`` remains the only principled use of the word "probability".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from ..env.draft import HeroTable
from .knowledge import CORE_CAPS, StructuredKnowledge

#: Default proxy weights.  Deliberately explicit and easy to override.
DEFAULT_WEIGHTS: dict[str, float] = {
    "hero_priority": 0.25,
    "role_coverage": 0.25,
    "capability_coverage": 0.15,
    "synergy": 0.15,
    "counter": 0.20,
}

PHASE_CAPS: dict[str, tuple[str, ...]] = {
    "early": ("前排", "开团", "控制", "机动"),
    "mid": ("爆发", "消耗", "切入"),
    "late": ("持续输出", "保护", "推进"),
}

PHASE_TEXT = {
    "early": "前期节奏：依靠前排/开团/控制争夺第一波资源点",
    "mid": "中期爆发：利用高爆发与消耗在关键野区/龙区形成以多打少",
    "late": "后期团战：持续输出与保护体系支撑正面团战",
}

PROXY_CAVEAT = (
    "proxy structural score only — not a win probability; "
    "no calibrated value model passed the project's credibility gate"
)


@dataclass(frozen=True)
class LineupAssessment:
    own: tuple[int, ...]
    opp: tuple[int, ...]
    date: str
    components: Mapping[str, float]
    advantage: float
    power_spikes: Mapping[str, float]
    win_conditions: tuple[str, ...]
    caveat: str = PROXY_CAVEAT

    def as_dict(self) -> dict:
        return {
            "own": list(self.own),
            "opp": list(self.opp),
            "date": self.date,
            "components": dict(self.components),
            "advantage": self.advantage,
            "power_spikes": dict(self.power_spikes),
            "win_conditions": list(self.win_conditions),
            "caveat": self.caveat,
        }


class SituationValue:
    """Evaluate a (partial) lineup from the visible state only."""

    def __init__(self, knowledge: StructuredKnowledge,
                 hero_table: HeroTable | None = None,
                 date: str | None = None,
                 weights: Mapping[str, float] | None = None):
        self.knowledge = knowledge
        self.table = hero_table
        self.date = str(date or "2026-01-01")[:10]
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self._pos = {int(h): i for i, h in enumerate(hero_table.hero_ids)} if hero_table else {}

    # -- primitives --------------------------------------------------------
    def _priority(self, hero_id: int) -> float:
        if self.table is None:
            return 0.5
        i = self._pos.get(int(hero_id))
        if i is None:
            return 0.0
        pick = float(self.table.meta_pick_rate[i])
        ban = float(self.table.meta_ban_rate[i])
        return 0.5 * (pick + ban)

    def _role(self, hero_id: int) -> str:
        if self.table is not None and int(hero_id) in self._pos:
            vec = self.table.role_onehot[self._pos[int(hero_id)]]
            names = ("对抗路", "打野", "中路", "发育路", "游走", "unknown")
            role = names[int(vec.argmax())]
            if role != "unknown":
                return role
        card = self.knowledge.skill(int(hero_id))
        return card.role if card else "unknown"

    def _roles(self, picks: Sequence[int]) -> float:
        roles = {self._role(h) for h in picks if self._role(h) != "unknown"}
        return len(roles) / 5.0

    def _capability_coverage(self, picks: Sequence[int]) -> float:
        vec = sum((self.knowledge.capabilities(h) for h in picks),
                  start=np.zeros(len(CORE_CAPS), dtype=np.float32))
        return float((vec > 0).sum()) / len(CORE_CAPS)

    @staticmethod
    def _pair_scores(picks: Sequence[int], knowledge: StructuredKnowledge) -> tuple[float, float]:
        ids = [int(h) for h in picks]
        if len(ids) < 2:
            return 0.0, 0.0
        syn, ctr = 0.0, 0.0
        n = 0
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                n += 1
                syn += knowledge.synergy(a, b)
                rel = knowledge.relation(a, b)
                if rel == "counters":
                    ctr += 1.0
                elif rel == "countered_by":
                    ctr -= 1.0
        return syn / n, ctr / n

    def _cross_counter(self, own: Sequence[int], opp: Sequence[int]) -> float:
        if not own or not opp:
            return 0.0
        total = 0.0
        for a in own:
            for b in opp:
                rel = self.knowledge.relation(int(a), int(b))
                if rel == "counters":
                    total += 1.0
                elif rel == "countered_by":
                    total -= 1.0
        return total / (len(own) * len(opp))

    def _phase_coverage(self, picks: Sequence[int], caps: tuple[str, ...]) -> float:
        index = [CORE_CAPS.index(c) for c in caps if c in CORE_CAPS]
        if not index:
            return 0.0
        vec = sum((self.knowledge.capabilities(h) for h in picks),
                  start=np.zeros(len(CORE_CAPS), dtype=np.float32))
        return float((vec[index] > 0).sum()) / len(index)

    # -- public API --------------------------------------------------------
    def evaluate(self, own: Sequence[int], opp: Sequence[int],
                 date: str | None = None) -> LineupAssessment:
        when = str(date or self.date)[:10]
        own_ids, opp_ids = tuple(int(h) for h in own), tuple(int(h) for h in opp)
        own_syn, own_ctr = self._pair_scores(own_ids, self.knowledge)
        opp_syn, opp_ctr = self._pair_scores(opp_ids, self.knowledge)
        components = {
            "hero_priority": (
                sum(self._priority(h) for h in own_ids) / max(1, len(own_ids))
                - sum(self._priority(h) for h in opp_ids) / max(1, len(opp_ids))
            ),
            "role_coverage": self._roles(own_ids) - self._roles(opp_ids),
            "capability_coverage": (
                self._capability_coverage(own_ids) - self._capability_coverage(opp_ids)
            ),
            "synergy": own_syn - opp_syn,
            "counter": self._cross_counter(own_ids, opp_ids) + (own_ctr - opp_ctr) * 0.25,
        }
        advantage = float(max(-1.0, min(1.0, sum(
            self.weights.get(k, 0.0) * v for k, v in components.items()
        ) / max(1e-9, sum(self.weights.values())))))
        spikes = {
            phase: max(-1.0, min(1.0,
                self._phase_coverage(own_ids, caps) - self._phase_coverage(opp_ids, caps)))
            for phase, caps in PHASE_CAPS.items()
        }
        conditions = tuple(
            f"{PHASE_TEXT[p]}（结构差 {spikes[p]:+.2f}）"
            for p in ("early", "mid", "late") if spikes[p] >= 0.2
        ) or ("无明显单阶段结构优势；按阵容完整度与反制关系决策",)
        return LineupAssessment(
            own=own_ids, opp=opp_ids, date=when, components=components,
            advantage=advantage, power_spikes=spikes, win_conditions=conditions,
        )

    def value_margin(self, blue: Sequence[int], red: Sequence[int],
                     date: str | None = None) -> float:
        """Alias for ``evaluate(...).advantage`` used by search/series layers."""
        return self.evaluate(blue, red, date).advantage

    # -- search-facing adapter ---------------------------------------------
    def __call__(self, state, side: str) -> float:
        """Leaf evaluator for MCTS: value from ``side``'s perspective."""
        opp = "red" if side == "blue" else "blue"
        if getattr(state, "done", False):
            blue, red = state.final_lineups()
        else:
            blue, red = state.picks("blue"), state.picks("red")
        own, enemy = (blue, red) if side == "blue" else (red, blue)
        date = getattr(state, "current_date", None) or self.date
        return self.evaluate(own, enemy, date).advantage
