"""BP Benchmark: one fixed protocol so scores are comparable across algorithms.

The benchmark composes ``kplbp.bench.tasks`` (task construction / time splits),
``kplbp.bench.metrics`` (per-decision scoring) and ``kplbp.env.draft`` (rules and
action space).  It never reimplements those rules.
"""

from __future__ import annotations

from .coach_prediction import BenchmarkBundle, build_benchmark
from .protocol import (
    BENCHMARK_SPLITS,
    DATASET_VERSION,
    DEFAULT_AS_OF_DATE,
    DEFAULT_SEED,
    RULESETS,
    SPLIT_VERSION,
    SUPPORTED_DATASET_VERSIONS,
    SUPPORTED_SPLIT_VERSIONS,
    UNSUPPORTED_RULESET_REASONS,
)

__all__ = [
    "build_benchmark",
    "BenchmarkBundle",
    "DATASET_VERSION",
    "SPLIT_VERSION",
    "RULESETS",
    "BENCHMARK_SPLITS",
    "DEFAULT_SEED",
    "DEFAULT_AS_OF_DATE",
    "SUPPORTED_DATASET_VERSIONS",
    "SUPPORTED_SPLIT_VERSIONS",
    "UNSUPPORTED_RULESET_REASONS",
]
