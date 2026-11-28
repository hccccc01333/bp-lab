"""Frozen protocol constants for the coach-prediction benchmark.

A leaderboard number is only a claim when the experiment record pins down the
dataset, the split scheme, the ruleset and the candidate pool.  This module
holds those identifiers.  Nothing here reads data or constructs tasks, so it
is cheap to import from CLI code, experiment records and reports.

The three rulesets are deliberately *markers*, not aliases:

``kpl_global_bp``
    Official KPL games with the series-wide (fearless) hero pool, 4- or 5-ban
    era both admitted.  This is the only ruleset the current corpus supports.
``training_room_bp``
    Custom-room games.  No such rows exist in ``games.parquet``; building it
    would silently mix official matches with custom-room samples.
``ranked_bp``
    Ranked / peak games.  Ranked *meta* tables exist (``dapan_prior``,
    ``peak_bp_fresh``) but there is no ranked decision corpus to label tasks.
"""

from __future__ import annotations

from typing import Final

#: Identity of the processed decision corpus.
DATASET_VERSION: Final[str] = "bp_dataset_v1"

#: Identity of the chronological split scheme (train / val / test / forward).
SPLIT_VERSION: Final[str] = "forward_v1"

#: Supported ruleset markers.  Only the first one is currently buildable.
RULESETS: Final[tuple[str, ...]] = ("kpl_global_bp", "training_room_bp", "ranked_bp")

#: Emit a hard error rather than guess when a caller uses an unknown version.
SUPPORTED_DATASET_VERSIONS: Final[tuple[str, ...]] = (DATASET_VERSION,)
SUPPORTED_SPLIT_VERSIONS: Final[tuple[str, ...]] = (SPLIT_VERSION,)

#: The three splits materialised by :func:`research.benchmarks.build_benchmark`.
BENCHMARK_SPLITS: Final[tuple[str, ...]] = ("train", "val", "test")

DEFAULT_SEED: Final[int] = 42
DEFAULT_AS_OF_DATE: Final[str] = "2026-10-31"

#: Explanation attached to the NotImplementedError for unsupported rulesets.
UNSUPPORTED_RULESET_REASONS: Final[dict[str, str]] = {
    "training_room_bp": (
        "training_room_bp is a custom-room ruleset marker. The current corpus "
        "(data/processed/games.parquet) contains only official competitive "
        "matches and has no training-room flag; building this ruleset would "
        "silently mix official decisions into a custom-room benchmark. A "
        "separate labelled custom-room corpus is required."
    ),
    "ranked_bp": (
        "ranked_bp is the ranked/peak ruleset marker. Ranked meta tables exist "
        "(data/processed/dapan_prior.parquet, peak_bp_fresh.parquet) but there "
        "is no ranked/peak *decision* corpus with coach labels, so no tasks can "
        "be constructed without borrowing official KPL games."
    ),
}


def validate_versions(dataset_version: str, split_version: str) -> None:
    """Raise ``ValueError`` for version strings this protocol cannot honour."""
    if dataset_version not in SUPPORTED_DATASET_VERSIONS:
        raise ValueError(
            f"unsupported dataset_version={dataset_version!r}; "
            f"supported={list(SUPPORTED_DATASET_VERSIONS)}"
        )
    if split_version not in SUPPORTED_SPLIT_VERSIONS:
        raise ValueError(
            f"unsupported split_version={split_version!r}; "
            f"supported={list(SUPPORTED_SPLIT_VERSIONS)}"
        )


def validate_ruleset(ruleset: str) -> None:
    """Validate a ruleset marker and reject the two that are not buildable."""
    if ruleset not in RULESETS:
        raise ValueError(f"unsupported ruleset={ruleset!r}; supported={list(RULESETS)}")
    if ruleset in UNSUPPORTED_RULESET_REASONS:
        raise NotImplementedError(UNSUPPORTED_RULESET_REASONS[ruleset])
