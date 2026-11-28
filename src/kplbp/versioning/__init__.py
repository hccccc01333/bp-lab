"""Rolling version-integrity data contract -- public API.

Quick start::

    from kplbp.versioning import (
        resolve_revision, resolve_revisions, asof_legal_pool,
        revision_pair_key, validate_table, read_table,
    )

    rev = resolve_revision(105, "2024-06-01", revisions, lag_days=0,
                           enactment_buffer_days=0)
    pool = asof_legal_pool(hero_ids, match_date, registry, revisions)
    combo = revision_pair_key(105, 109, row.revision_map)

All derived tables live under ``data/processed/versioning/`` and are
append-only.  Every experiment must record ``data_version``.  See
``docs/rolling_version_contract.md``.
"""

from __future__ import annotations

from .asof import (
    AsOfPoolResult,
    PROXY_FIRST_USE_NOTE,
    asof_legal_pool,
    effective_query_point,
    resolve_revision,
    resolve_revisions,
    revision_pair_key,
    revision_pair_keys,
    suspected_future_heroes,
    to_shanghai_date,
)
from .schema import (
    BP_RULE_UNSUPPORTED,
    CHANGE_CLASSES,
    CONTRACT_VERSION,
    DATASET_QUALITIES,
    SUPPORTED_SEQUENCE_TEMPLATES,
    UNSUPPORTED_BAN_COUNTS,
    DEFAULT_DATASET_QUALITY,
    DEFAULT_MIN_FIRST_SEEN_CONFIDENCE,
    FIRST_SEEN_SOURCES,
    FIRST_SEEN_STATUSES,
    INDEPENDENT_FIRST_SEEN_SOURCES,
    PATCH_SOURCES,
    RevisionAmbiguityError,
    SchemaViolation,
    ValidationReport,
    append_table,
    compute_data_version,
    low_confidence_buffer_decisions,
    quarantine_mask,
    read_table,
    quarantined_hero_ids,
    table_hash,
    unverified_hero_ids,
    validate_bp_decision_asof,
    validate_hero_registry,
    validate_hero_revision,
    validate_manifest_alignment,
    validate_patch_events,
    validate_references,
    validate_table,
    validate_tournament_patch,
    verify_manifest,
    write_manifest,
    write_table,
)

__all__ = [
    "CONTRACT_VERSION", "CHANGE_CLASSES", "PATCH_SOURCES",
    "BP_RULE_UNSUPPORTED", "UNSUPPORTED_BAN_COUNTS", "SUPPORTED_SEQUENCE_TEMPLATES",
    "FIRST_SEEN_SOURCES", "INDEPENDENT_FIRST_SEEN_SOURCES", "FIRST_SEEN_STATUSES",
    "DATASET_QUALITIES", "DEFAULT_DATASET_QUALITY",
    "DEFAULT_MIN_FIRST_SEEN_CONFIDENCE",
    "SchemaViolation", "RevisionAmbiguityError", "ValidationReport",
    "effective_query_point", "resolve_revision", "resolve_revisions",
    "asof_legal_pool", "AsOfPoolResult", "suspected_future_heroes",
    "PROXY_FIRST_USE_NOTE", "revision_pair_key", "revision_pair_keys",
    "to_shanghai_date", "quarantine_mask",
    "validate_table", "validate_hero_registry", "validate_patch_events",
    "validate_hero_revision", "validate_tournament_patch",
    "validate_bp_decision_asof", "validate_references",
    "unverified_hero_ids", "quarantined_hero_ids",
    "low_confidence_buffer_decisions",
    "validate_manifest_alignment",
    "read_table", "write_table", "append_table",
    "compute_data_version", "table_hash", "write_manifest", "verify_manifest",
]
