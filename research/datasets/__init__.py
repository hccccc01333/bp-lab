"""Dataset snapshots, versioning and validity gate."""

from .lagged_features import LaggedMetaRates
from .validity import (
    VALIDITY_POLICIES,
    audit_validity,
    hero_masks_for_tasks,
    resolve_games_path,
    resolve_task_adjustments,
    sample_weights_for_tasks,
    stale_hero_ids,
)
from .versioning import VersionLedger, audit_version_drift

__all__ = [
    "VALIDITY_POLICIES",
    "resolve_games_path",
    "audit_validity",
    "stale_hero_ids",
    "hero_masks_for_tasks",
    "sample_weights_for_tasks",
    "resolve_task_adjustments",
    "LaggedMetaRates",
    "VersionLedger",
    "audit_version_drift",
]
