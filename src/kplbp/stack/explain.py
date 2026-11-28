"""Layer 6 — decision explanation and backtesting.

Unlike ``explain.ExplanationRouter`` (one channel for one recommendation),
this module produces the four artefacts the architecture asks for:

1. a recommendation reason,
2. alternative paths with their proxy deltas,
3. likely opponent counters with severity,
4. a strategy comparison table.

``Backtester`` is a small, deterministic decision-level replay harness; it
complements (does not replace) the unified single-hand ``bench/runner.py`` and
the series-level scripts that already exist in the repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .knowledge import StructuredKnowledge
from .value import PROXY_CAVEAT, SituationValue

CHANNEL_TEXT = {
    "hero_priority": "版本优先级",
    "role_coverage": "分路补全",
    "capability_coverage": "能力覆盖",
    "synergy": "体系协同",
    "counter": "克制关系",
}


@dataclass
class DecisionExplanation:
    hero_id: int
    reason: str
    channel: str
    alternatives: list[dict]
    opponent_counters: list[dict]
    strategy_compare: list[dict]
    caveats: tuple[str, ...] = (
        PROXY_CAVEAT,
        "解释基于当前可见前缀与历史先验，不构成胜率保证",
        "关系条目为官方设计意图或历史频率，不是实测因果效应",
    )

    def as_dict(self) -> dict:
        return {
            "hero_id": self.hero_id, "reason": self.reason, "channel": self.channel,
            "alternatives": self.alternatives,
            "opponent_counters": self.opponent_counters,
            "strategy_compare": self.strategy_compare,
            "caveats": list(self.caveats),
        }


class DecisionExplainer:
    """Build a multi-channel explanation from the same proxy value model."""

    def __init__(self, knowledge: StructuredKnowledge, value: SituationValue,
                 response_model=None):
        self.knowledge = knowledge
        self.value = value
        self.response = response_model

    @staticmethod
    def _picks(state, side: str) -> list[int]:
        return [int(h) for h in state.picks(side)]

    def _delta(self, own: Sequence[int], opp: Sequence[int],
               hero_id: int, date: str) -> tuple[float, str, dict[str, float]]:
        base = self.value.evaluate(own, opp, date)
        new = self.value.evaluate(list(own) + [int(hero_id)], opp, date)
        deltas = {k: new.components[k] - base.components[k]
                  for k in new.components}
        channel = max(deltas, key=lambda k: abs(deltas[k]))
        return new.advantage - base.advantage, channel, deltas

    def _reason(self, hero_id: int, channel: str,
                deltas: Mapping[str, float], delta: float) -> str:
        name = card.name if (card := self.knowledge.skill(hero_id)) else str(hero_id)
        label = CHANNEL_TEXT.get(channel, "综合评分")
        strength = float(deltas.get(channel, 0.0))
        return f"{label}：{name} 使{label}结构差变化 {strength:+.2f}（代理收益合计 {delta:+.3f}，非胜率）"

    def explain(self, state, hero_id: int, *, alternatives: Sequence[int] | None = None,
                series=None, router=None) -> DecisionExplanation:
        side = state.current_side
        opp_side = "red" if side == "blue" else "blue"
        own, opp = self._picks(state, side), self._picks(state, opp_side)
        date = str(getattr(state, "current_date", None) or self.value.date)[:10]
        delta, channel, deltas = self._delta(own, opp, hero_id, date)
        reason = self._reason(hero_id, channel, deltas, delta)
        if router is not None:
            extra = router.explain(state, hero_id)
            if extra and extra.get("headline"):
                reason = f"{extra['headline']}；{reason}"

        alt_ids = list(alternatives or [])
        alt_out: list[dict] = []
        for alt in alt_ids:
            d, ch, dd = self._delta(own, opp, alt, date)
            alt_out.append({
                "hero_id": int(alt),
                "score": round(float(d), 4),
                "reason": self._reason(int(alt), ch, dd, d),
            })
        alt_out.sort(key=lambda x: -x["score"])

        counters: list[dict] = []
        if self.response is not None:
            obs = state.observe()
            probs = self.response.predict(obs)
            ids = self.response.hero_ids if hasattr(self.response, "hero_ids") else ()
            candidates = []
            for i in np.argsort(-probs)[:12]:
                if probs[i] <= 0:
                    continue
                cand = int(ids[i]) if len(ids) == len(probs) else int(i)
                if cand == int(hero_id) or cand in own:
                    continue
                rel = self.knowledge.relation(cand, int(hero_id))
                if rel == "counters":
                    note = next((r.note for r in self.knowledge.find_relations(cand, int(hero_id))
                                 if r.note), "官方克制关系条目")
                    candidates.append({
                        "hero_id": cand,
                        "probability": round(float(probs[i]), 3),
                        "why": note,
                        "severity": "高" if probs[i] >= 0.15 else "中" if probs[i] >= 0.06 else "低",
                    })
            counters = candidates[:3]

        aware = delta - sum(
            c["probability"] * 0.5 for c in counters
        )
        compare = [
            {"name": "proxy_value", "score": round(float(delta), 4), "delta": 0.0},
            {"name": "opponent_aware", "score": round(float(aware), 4),
             "delta": round(float(aware - delta), 4)},
        ]
        caveats = list(DecisionExplanation.caveats)
        if series is not None:
            caveats.append("系列赛口径：跨局已用英雄与比分状态已计入资源视图，不改变代理价值边界")
        return DecisionExplanation(
            hero_id=int(hero_id), reason=reason, channel=channel,
            alternatives=alt_out, opponent_counters=counters,
            strategy_compare=compare, caveats=tuple(caveats),
        )


@dataclass
class BacktestResult:
    name: str
    n: int
    top1: float
    top3: float
    per_phase: Mapping[str, dict]
    details: list[dict]

    def as_dict(self) -> dict:
        return {
            "name": self.name, "n": self.n, "top1": round(self.top1, 4),
            "top3": round(self.top3, 4), "per_phase": dict(self.per_phase),
        }


class Backtester:
    """Replay ``(state, actual_hero_id)`` cases against ranked policies."""

    def run(self, cases: Iterable[tuple[object, int]],
            policy: Callable[[object], Sequence[int]], name: str = "policy") -> BacktestResult:
        hits1 = hits3 = 0
        phases: dict[str, dict] = {}
        details: list[dict] = []
        n = 0
        for state, actual in cases:
            ranked = [int(h) for h in policy(state)]
            h1 = bool(ranked and ranked[0] == int(actual))
            h3 = int(actual) in ranked[:3]
            hits1 += int(h1)
            hits3 += int(h3)
            n += 1
            phase = str(getattr(state, "current_action", "unknown"))
            bucket = phases.setdefault(phase, {"n": 0, "top1": 0, "top3": 0})
            bucket["n"] += 1
            bucket["top1"] += int(h1)
            bucket["top3"] += int(h3)
            details.append({"actual": int(actual), "top1": h1, "top3": h3, "phase": phase})
        per_phase = {
            p: {
                "n": b["n"],
                "top1": b["top1"] / b["n"] if b["n"] else 0.0,
                "top3": b["top3"] / b["n"] if b["n"] else 0.0,
            }
            for p, b in phases.items()
        }
        return BacktestResult(
            name=name, n=n,
            top1=hits1 / n if n else 0.0, top3=hits3 / n if n else 0.0,
            per_phase=per_phase, details=details,
        )

    def compare(self, cases: Iterable[tuple[object, int]],
                policies: Mapping[str, Callable[[object], Sequence[int]]]) -> dict[str, BacktestResult]:
        cases = list(cases)
        return {name: self.run(cases, policy, name) for name, policy in policies.items()}
