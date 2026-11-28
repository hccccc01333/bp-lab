"""Six-layer orchestration entry point.

    StructuredKnowledge -> SituationValue -> OpponentResponseModel
        -> MCTSSearch -> SeriesDecision -> DecisionExplainer / Backtester

The pipeline is assembled from the repository's existing assets and the new
gap-filling modules; it does NOT train anything at import time and does not
claim a win-rate model.  See ``docs/STACK_ARCHITECTURE.md`` for the full
architecture-to-code map and epistemic boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from ..env.draft import HeroTable
from ..rl.response_model import OpponentResponseModel, ResponseConfig
from ..search.mcts import MCTSConfig, MCTSSearch, SearchResult
from .explain import BacktestResult, Backtester, DecisionExplanation, DecisionExplainer
from .knowledge import StructuredKnowledge
from .series import SeriesDecision, SeriesPlan
from .value import SituationValue


@dataclass
class StackRecommendation:
    hero_id: int
    score: float
    alternatives: list[tuple[int, float]]
    explanation: DecisionExplanation
    search: SearchResult

    def as_dict(self) -> dict:
        return {
            "hero_id": self.hero_id,
            "score": round(float(self.score), 4),
            "alternatives": [[int(h), round(float(s), 4)] for h, s in self.alternatives],
            "explanation": self.explanation.as_dict(),
            "search": {
                "simulations": self.search.simulations,
                "root_value": round(float(self.search.root_value), 4),
            },
        }


class KPLBPStack:
    """End-to-end decision stack for a single draft hand or a whole series."""

    def __init__(self, knowledge: StructuredKnowledge, value: SituationValue,
                 response: OpponentResponseModel, search: MCTSSearch,
                 explainer: DecisionExplainer, series: SeriesDecision | None = None):
        self.knowledge = knowledge
        self.value = value
        self.response = response
        self.search = search
        self.explainer = explainer
        self.series = series

    @classmethod
    def build(cls, hero_table: HeroTable, *, root: str | Path | None = None,
              logged_decisions: Iterable[dict | tuple[str, int, int]] | None = None,
              date: str | None = None, mcts_config: MCTSConfig | None = None,
              response_config: ResponseConfig | None = None) -> "KPLBPStack":
        knowledge = StructuredKnowledge(root=root) if root is not None else StructuredKnowledge()
        value = SituationValue(knowledge, hero_table, date=date)
        response = OpponentResponseModel(hero_table.hero_ids, response_config)
        if logged_decisions is not None:
            response.fit(logged_decisions)
        search = MCTSSearch(value, response, mcts_config)
        explainer = DecisionExplainer(knowledge, value, response)
        series = SeriesDecision(hero_table, knowledge, value)
        return cls(knowledge, value, response, search, explainer, series)

    # -- layer 4 + 6 -------------------------------------------------------
    def recommend(self, state, topk: int = 3, *, router=None,
                  series=None) -> StackRecommendation:
        result = self.search.search(state)
        ids = np.asarray(tuple(state.hero_ids) if hasattr(state, "hero_ids")
                         else self.response.hero_ids)
        legal = state.legal_mask()
        order = np.flatnonzero(legal)
        order = order[np.argsort(-result.probs[order])][: max(1, topk)]
        best = int(ids[order[0]])
        alternatives = [(int(ids[i]), float(result.probs[i])) for i in order[1:]]
        explanation = self.explainer.explain(
            state, best, alternatives=[h for h, _ in alternatives],
            series=series, router=router,
        )
        return StackRecommendation(
            hero_id=best, score=float(result.probs[order[0]]),
            alternatives=alternatives, explanation=explanation, search=result,
        )

    # -- layer 5 -----------------------------------------------------------
    def plan_series(self, series_state, topk: int = 3) -> SeriesPlan:
        if self.series is None:
            raise RuntimeError("stack was built without a hero table")
        return self.series.plan(series_state,
                                search_fn=lambda s: self.search.search(s), topk=topk)

    # -- layer 6 -----------------------------------------------------------
    def explain(self, state, hero_id: int, **kwargs) -> DecisionExplanation:
        return self.explainer.explain(state, hero_id, **kwargs)

    def backtest(self, cases: Iterable[tuple[object, int]],
                 policies: Mapping[str, Callable[[object], Sequence[int]]]) -> dict[str, BacktestResult]:
        return Backtester().compare(cases, policies)
