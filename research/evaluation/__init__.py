"""Evaluation tools for the BP Research Lab.

All four entry points consume the ``Prediction`` / ``DecisionTask`` contract
from ``research.core`` and the metrics/statistics in ``kplbp.bench``.  They are
pure functions of their arguments: no global state, no file writes, fixed
seeds give reproducible results.
"""

from __future__ import annotations

from .bootstrap import paired_compare
from .calibration import calibration_report
from .leakage_audit import audit_leakage
from .metrics import evaluate_policy

__all__ = [
    "evaluate_policy",
    "paired_compare",
    "audit_leakage",
    "calibration_report",
]
