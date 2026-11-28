"""Experiment lifecycle: registry, preflight, run, verdict, archive, compare."""

from __future__ import annotations

from .compare import compare_experiments
from .preflight import PreflightResult, preflight
from .registry import EXPERIMENTS, REQUIRED_KEYS, ExperimentRegistry
from .runner import MIN_CLUSTERS, classify_verdict, run_experiment

__all__ = [
    "ExperimentRegistry",
    "REQUIRED_KEYS",
    "EXPERIMENTS",
    "preflight",
    "PreflightResult",
    "run_experiment",
    "compare_experiments",
    "classify_verdict",
    "MIN_CLUSTERS",
]
