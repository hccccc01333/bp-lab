"""Six-layer KPL BP decision stack.

Layer -> module map
-------------------
1. Structured knowledge   : :mod:`kplbp.stack.knowledge`
2. Situation value        : :mod:`kplbp.stack.value`
3. Opponent response model: :mod:`kplbp.rl.response_model`
4. Legal-action MCTS      : :mod:`kplbp.search.mcts`
5. Series decisions       : :mod:`kplbp.stack.series`
6. Explanation & backtest : :mod:`kplbp.stack.explain`
Orchestrator              : :mod:`kplbp.stack.pipeline`

All value outputs are proxies, not win probabilities.
"""

from .explain import Backtester, BacktestResult, DecisionExplanation, DecisionExplainer
from .knowledge import HeroSkill, Relation, StructuredKnowledge, VersionEvent
from .pipeline import KPLBPStack, StackRecommendation
from .series import ResourceState, SeriesDecision, SeriesOption, SeriesPlan
from .value import LineupAssessment, SituationValue

__all__ = [
    "Backtester", "BacktestResult", "DecisionExplanation", "DecisionExplainer",
    "HeroSkill", "KPLBPStack", "LineupAssessment", "Relation", "ResourceState",
    "SeriesDecision", "SeriesOption", "SeriesPlan", "StackRecommendation",
    "StructuredKnowledge", "SituationValue", "VersionEvent",
]
