"""Layer 5 — series-level decision support.

``env.series.SeriesState`` already owns score, side rules, fearless pools and
the game-7 blind draft.  The missing piece is a *decision view* that exposes
remaining hero resources across games and turns a search result into a plan.
No game outcome is predicted here; the only probability API in the project
remains ``env.series_value.series_win_prob`` with an externally supplied p.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np

from ..env.draft import HeroTable
from ..env.series import SeriesState
from .knowledge import StructuredKnowledge
from .value import PROXY_CAVEAT, SituationValue


@dataclass
class ResourceState:
    bo: int
    game_index: int
    max_wins: int
    score: Mapping[str, int]
    match_point: Mapping[str, bool]
    used: Mapping[str, tuple[int, ...]]
    remaining: Mapping[str, tuple[int, ...]]
    remaining_strength: Mapping[str, float]
    scarce_roles: Mapping[str, tuple[str, ...]]

    def as_dict(self) -> dict:
        return {
            "bo": self.bo, "game_index": self.game_index,
            "max_wins": self.max_wins, "score": dict(self.score),
            "match_point": dict(self.match_point),
            "used": {k: list(v) for k, v in self.used.items()},
            "remaining": {k: list(v) for k, v in self.remaining.items()},
            "remaining_strength": dict(self.remaining_strength),
            "scarce_roles": {k: list(v) for k, v in self.scarce_roles.items()},
        }


@dataclass
class SeriesOption:
    hero_id: int
    score: float
    note: str


@dataclass
class SeriesPlan:
    game_index: int
    bo: int
    score: Mapping[str, int]
    side: str
    blind: bool
    match_point: Mapping[str, bool]
    options: list[SeriesOption]
    resources: ResourceState
    caveats: tuple[str, ...] = (PROXY_CAVEAT,)


class SeriesDecision:
    """Resource accounting and per-game option planning for BO3/BO5/BO7."""

    _pos: dict[int, int] = field(default_factory=dict, init=False, repr=False)

    def __init__(self, hero_table: HeroTable,
                 knowledge: StructuredKnowledge | None = None,
                 value: SituationValue | None = None):
        self.table = hero_table
        self.knowledge = knowledge
        self.value = value
        self.ids = tuple(int(h) for h in hero_table.hero_ids)
        self._pos = {h: i for i, h in enumerate(self.ids)}
        self._roles = np.asarray(hero_table.role_onehot).argmax(axis=1)
        self.role_names = ("对抗路", "打野", "中路", "发育路", "游走", "unknown")
        self._full_priority = float(
            (np.asarray(hero_table.meta_pick_rate) + np.asarray(hero_table.meta_ban_rate)).mean()
        ) or 1.0

    # -- resource accounting ----------------------------------------------
    def resources(self, series: SeriesState) -> ResourceState:
        max_wins = series.config.bo // 2 + 1
        resources: dict[str, tuple[int, ...]] = {}
        remaining: dict[str, tuple[int, ...]] = {}
        strength: dict[str, float] = {}
        scarce: dict[str, tuple[str, ...]] = {}
        for team in ("A", "B"):
            used = set(int(h) for h in series.used.get(team, ()))
            avail = [h for h in self.ids if h not in used]
            resources[team] = tuple(sorted(used))
            remaining[team] = tuple(avail)
            vals = [
                float(self.table.meta_pick_rate[i] + self.table.meta_ban_rate[i])
                for h in avail if (i := self._index(h)) is not None
            ]
            strength[team] = float(np.mean(vals) / (2 * self._full_priority)) if vals else 0.0
            counts = {name: int((self._roles[[self._index(h) for h in avail
                        if self._index(h) is not None]] == idx).sum())
                      for idx, name in enumerate(self.role_names[:5])}
            scarce[team] = tuple(name for name, n in counts.items() if n < 3)
        return ResourceState(
            bo=series.config.bo, game_index=series.game_index, max_wins=max_wins,
            score=dict(series.score),
            match_point={t: series.score.get(t, 0) >= max_wins - 1 for t in ("A", "B")},
            used=resources, remaining=remaining,
            remaining_strength=strength, scarce_roles=scarce,
        )

    def _index(self, hero_id: int) -> int | None:
        pos = self._pos.get(int(hero_id))
        return pos

    # -- planning ----------------------------------------------------------
    def plan(self, series: SeriesState,
             search_fn: Callable[[object], object] | None = None,
             topk: int = 3) -> SeriesPlan:
        res = self.resources(series)
        blind = bool(getattr(series.draft, "__class__", None) and
                     type(series.draft).__name__ == "BlindPickState")
        side = series.current_side if series.draft is not None and not series.done else "—"
        options: list[SeriesOption] = []
        if series.draft is not None and not series.done and not series.draft_done:
            note = ("第7局盲选：对手选择不可见，优先阵容完整度"
                    if blind else
                    "赛点局：注意保留后续局英雄资源"
                    if any(res.match_point.values()) else
                    "常规局：按可见局面与剩余资源决策")
            if search_fn is not None:
                result = search_fn(series.draft)
                probs = getattr(result, "probs", None)
                if probs is not None:
                    order = np.argsort(-np.asarray(probs))[: max(0, topk)]
                    options = [SeriesOption(
                        hero_id=int(self.ids[int(i)]),
                        score=float(np.asarray(probs)[int(i)]),
                        note=note,
                    ) for i in order if probs[int(i)] > 0]
        return SeriesPlan(
            game_index=series.game_index, bo=series.config.bo,
            score=dict(series.score), side=side, blind=blind,
            match_point=res.match_point, options=options, resources=res,
        )
