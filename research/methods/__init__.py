"""Algorithm Zoo registry for coach-action prediction (A01-A05).

The Experiment Lab imports ``METHODS`` from here.  Keys are the stable
experiment codes; values are ``BPPolicy`` subclasses that expose
``fit(train_tasks, val_tasks=None)`` and ``predict(task)``.
"""

from __future__ import annotations

from research.methods.deep_learning import TransformerPolicy
from research.methods.recommendation import HeroEmbeddingLinearPolicy, TwoTowerPolicy
from research.methods.statistical import FrequencyPolicy
from research.methods.supervised import LightGBMRankerPolicy

#: Stable experiment-code -> class mapping consumed by the Experiment Lab.
METHODS: dict[str, type] = {
    "A01": FrequencyPolicy,
    "A02": LightGBMRankerPolicy,
    "A03": HeroEmbeddingLinearPolicy,
    "A04": TwoTowerPolicy,
    "A05": TransformerPolicy,
}

__all__ = [
    "METHODS",
    "FrequencyPolicy",
    "LightGBMRankerPolicy",
    "HeroEmbeddingLinearPolicy",
    "TwoTowerPolicy",
    "TransformerPolicy",
]
