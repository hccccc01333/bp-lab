"""Tests for the rolling version-integrity contract (schema + asof)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.versioning import (  # noqa: E402
    asof_legal_pool,
    compute_data_version,
    effective_query_point,
    quarantined_hero_ids,
    resolve_revision,
    resolve_revisions,
    revision_pair_key,
    revision_pair_keys,
    suspected_future_heroes,
    validate_hero_registry,
    validate_hero_revision,
    validate_manifest_alignment,
    verify_manifest,
    write_manifest,
    write_table,
)
from kplbp.versioning.schema import (  # noqa: E402
    SchemaViolation,
    read_table,
    unverified_hero_ids,
)


# --------------------------------------------------------------------------- #
# Fixtures: small in-memory tables
# --------------------------------------------------------------------------- #


def _revisions() -> pd.DataFrame:
    """Two heroes with contiguous intervals, one future hero."""
    return pd.DataFrame(
        {
            "hero_id": [101, 101, 102, 102, 103, 104],
            "revision_id": ["r101a", "r101b", "r102a", "r102b", "r103a", "r104a"],
            "valid_from": pd.to_datetime(
                ["2024-01-01", "2024-06-01", "2024-03-01", "2024-09-01", "2025-01-01", "2024-02-01"]
            ),
            "valid_to": pd.to_datetime(
                ["2024-06-01", None, "2024-09-01", None, None, None]
            ),
            "mechanism_break": [False, True, False, False, False, False],
            "revision_index": [0, 1, 0, 1, 0, 0],
            "change_class": ["new_hero", "rework", "new_hero", "minor_numeric", "new_hero", "new_hero"],
            "first_change_id": ["e1", "e2", "e3", "e4", "e5", "e6"],
        }
    )


def _registry() -> pd.DataFrame:
    """101/102 have independent launch dates; 103 launches in 2025; 104 unknown."""
    return pd.DataFrame(
        {
            "hero_id": [101, 102, 103, 104],
            "hero_name": ["A", "B", "C", "D"],
            "first_seen": pd.to_datetime(
                ["2024-01-01", "2024-03-01", "2025-01-01", None]
            ),
            "aliases": [["a"], ["b"], ["c"], []],
            "source": ["camp", "camp", "camp", "tianyuan"],
            "first_seen_source": ["camp", "tianyuan", "camp", "unknown"],
            "first_seen_confidence": [1.0, 0.8, 0.9, 0.0],
            "first_seen_status": ["known", "known", "known", "unknown"],
            "proxy_first_use_date": pd.to_datetime(
                ["2024-01-01", "2024-03-05", "2025-01-01", "2024-02-15"]
            ),
        }
    )


# --------------------------------------------------------------------------- #
# 1. Interval resolution / boundaries
# --------------------------------------------------------------------------- #


def test_resolve_revision_left_closed_right_open_and_open_ended():
    revs = _revisions()
    assert resolve_revision(101, "2024-05-31", revs) == "r101a"
    assert resolve_revision(101, "2024-06-01", revs) == "r101b"  # left-closed
    assert resolve_revision(101, "2024-12-31", revs) == "r101b"  # null valid_to = +inf
    assert resolve_revision(102, "2024-08-31", revs) == "r102a"
    assert resolve_revision(102, "2024-09-01", revs) == "r102b"  # right-open
    assert resolve_revision(102, "2024-09-01", revs, lag_days=1) == "r102a"


def test_resolve_revision_unknown_hero_and_before_first_revision():
    revs = _revisions()
    assert resolve_revision(999, "2024-06-01", revs) is None
    assert resolve_revision(101, "2023-12-31", revs) is None
    assert resolve_revision(103, "2024-12-31", revs) is None  # future hero


def test_resolve_revisions_batch_order_dedup_and_missing():
    revs = _revisions()
    out = resolve_revisions([102, 101, 999, 102], "2024-05-01", revs)
    assert out == {102: "r102a", 101: "r101a"}
    assert list(out) == [102, 101]  # input order preserved
    assert resolve_revisions([], "2024-05-01", revs) == {}


# --------------------------------------------------------------------------- #
# 2. lag_days / enactment_buffer_days are separate knobs
# --------------------------------------------------------------------------- #


def test_lag_days_places_query_in_the_past():
    revs = _revisions()
    assert resolve_revision(101, "2024-06-04", revs, lag_days=3) == "r101b"
    assert resolve_revision(101, "2024-06-04", revs, lag_days=4) == "r101a"
    assert resolve_revisions([101], "2024-06-04", revs, lag_days=4) == {101: "r101a"}


def test_enactment_buffer_is_not_lag_and_must_be_non_negative():
    revs = _revisions()
    assert resolve_revision(101, "2024-06-03", revs, enactment_buffer_days=3) == "r101a"
    assert resolve_revision(101, "2024-06-04", revs, lag_days=1, enactment_buffer_days=2) == "r101b"
    q = effective_query_point("2024-06-04", lag_days=3, enactment_buffer_days=2)
    assert q == pd.Timestamp("2024-05-30")
    with pytest.raises(ValueError):
        resolve_revision(101, "2024-06-01", revs, enactment_buffer_days=-1)


# --------------------------------------------------------------------------- #
# 3. New-hero exclusion by independent first_seen
# --------------------------------------------------------------------------- #


def test_asof_legal_pool_keeps_unknown_but_excludes_future():
    revs, reg = _revisions(), _registry()
    # 104 has status='unknown' (no independent date): KEPT, not fabricated away.
    pool = asof_legal_pool([101, 102, 103, 104, 999], "2024-05-01", reg, revs)
    assert pool == [101, 102, 104]
    detail = asof_legal_pool(
        [101, 102, 103, 104, 999], "2024-05-01", reg, revs, return_details=True
    )
    assert detail.legal_hero_ids == [101, 102, 104]
    assert detail.degraded_hero_ids == [104]
    assert detail.first_seen_unverified is True
    assert detail.dataset_quality == "degraded"
    assert detail.suspected_future_hero_ids == []  # q is after all proxy dates

    pool_later = asof_legal_pool([101, 102, 103, 104], "2025-06-01", reg, revs)
    assert pool_later == [101, 102, 103, 104]
    # exclude_unverified is a sensitivity variant, never the default
    assert asof_legal_pool(
        [101, 102, 104], "2024-05-01", reg, revs, exclude_unverified=True
    ) == [101, 102]


def test_asof_legal_pool_lag_and_buffer_shift_the_launch_boundary():
    revs, reg = _revisions(), _registry()
    # 102 first_seen 2024-03-01; with buffer 10 the query point is 2024-02-20.
    assert asof_legal_pool([102], "2024-03-01", reg, revs, enactment_buffer_days=10) == []
    assert asof_legal_pool([102], "2024-03-11", reg, revs, enactment_buffer_days=10) == [102]
    assert asof_legal_pool([102], "2024-03-04", reg, revs, lag_days=3) == [102]  # q == first_seen
    assert asof_legal_pool([102], "2024-03-04", reg, revs, lag_days=4) == []  # q < first_seen


def test_quarantined_hero_is_hard_excluded_and_unverified_kept():
    revs = _revisions()
    reg = pd.DataFrame(
        {
            "hero_id": [101, 104, 105],
            "hero_name": ["A", "D", "E"],
            "first_seen": pd.to_datetime(["2024-01-01", None, None]),
            "aliases": [["a"], [], []],
            "source": ["camp", "camp", "camp"],
            "first_seen_source": ["camp", "unknown", "unknown"],
            "first_seen_confidence": [1.0, 0.0, 0.0],
            "first_seen_status": ["known", "unknown", "quarantined"],
            "proxy_first_use_date": pd.to_datetime(
                ["2024-01-01", "2024-02-15", "2024-03-01"]
            ),
        }
    )
    extra = pd.DataFrame(
        {
            "hero_id": [105],
            "revision_id": ["r105a"],
            "valid_from": pd.to_datetime(["2024-03-01"]),
            "valid_to": pd.to_datetime([None]),
            "mechanism_break": [False],
            "revision_index": [0],
            "change_class": ["new_hero"],
            "first_change_id": ["e7"],
        }
    )
    all_revs = pd.concat([revs, extra], ignore_index=True)
    detail = asof_legal_pool(
        [101, 104, 105], "2024-05-01", reg, all_revs, return_details=True
    )
    assert detail.legal_hero_ids == [101, 104]  # 105 quarantined -> hard excluded
    assert detail.degraded_hero_ids == [104]
    assert quarantined_hero_ids(reg) == [105]
    assert asof_legal_pool(
        [101, 104, 105], "2024-05-01", reg, all_revs, exclude_unverified=True
    ) == [101]
    # deprecated inverse alias still works
    assert asof_legal_pool(
        [101, 104, 105], "2024-05-01", reg, all_revs, include_unverified=False
    ) == [101]


def test_first_seen_status_overrides_confidence():
    reg = _registry()
    assert unverified_hero_ids(reg) == [104]
    reg.loc[reg.hero_id == 102, "first_seen_status"] = "quarantined"
    assert 102 in unverified_hero_ids(reg)
    assert quarantined_hero_ids(reg) == [102]


def test_suspected_future_heroes_is_audit_only():
    reg, revs = _registry(), _revisions()
    assert suspected_future_heroes([104], "2024-02-10", reg) == [104]
    detail = asof_legal_pool(
        [104], "2024-02-10", reg, revs, return_details=True
    )
    assert detail.legal_hero_ids == [104]  # unknown hero kept, not fabricated away
    assert detail.suspected_future_hero_ids == [104]  # flagged, not dropped


# --------------------------------------------------------------------------- #
# 4. Revision interval validation
# --------------------------------------------------------------------------- #


def test_valid_revision_table_passes():
    report = validate_hero_revision(_revisions(), raise_on_error=False)
    assert report.ok, report.errors


def test_invalid_revision_intervals_are_diagnosable():
    base = _revisions()
    # valid_to <= valid_from
    bad = base.copy()
    bad.loc[0, "valid_to"] = pd.Timestamp("2023-01-01")
    errors = validate_hero_revision(bad, raise_on_error=False).errors
    assert any("must be >" in e for e in errors)

    # overlap: first interval runs past the second's start
    overlap = base.copy()
    overlap.loc[0, "valid_to"] = pd.Timestamp("2024-07-01")
    errors = validate_hero_revision(overlap, raise_on_error=False).errors
    assert any("overlap" in e for e in errors)

    # gap: first interval ends before the second starts
    gap = base.copy()
    gap.loc[0, "valid_to"] = pd.Timestamp("2024-05-01")
    errors = validate_hero_revision(gap, raise_on_error=False).errors
    assert any("gap" in e for e in errors)

    # revision_index must follow valid_from order
    jump = base.copy()
    jump.loc[1, "revision_index"] = 7
    errors = validate_hero_revision(jump, raise_on_error=False).errors
    assert any("revision_index jumps" in e for e in errors)

    # null hero id
    null_id = base.copy()
    null_id.loc[0, "hero_id"] = None
    errors = validate_hero_revision(null_id, raise_on_error=False).errors
    assert any("null hero_id" in e or "not a non-null int64" in e for e in errors)


def test_registry_checks_independent_first_seen_source():
    reg = _registry()
    assert validate_hero_registry(reg, raise_on_error=False).ok

    bad = reg.copy()
    bad.loc[bad.hero_id == 104, "first_seen"] = pd.Timestamp("2024-02-01")
    errors = validate_hero_registry(bad, raise_on_error=False).errors
    assert any("requires first_seen=null" in e for e in errors)

    circular = reg.copy()
    circular.loc[circular.hero_id == 101, "first_seen_source"] = "games"
    errors = validate_hero_registry(circular, raise_on_error=False).errors
    assert any("NEVER games/bp/heroes.parquet" in e for e in errors)


# --------------------------------------------------------------------------- #
# 5. Combo / synergy version key
# --------------------------------------------------------------------------- #


def test_revision_pair_key_is_canonical_and_fails_closed():
    rmap = {"101": "r101a", "102": "r102a"}
    assert revision_pair_key(101, 102, rmap) == "r101a|r102a"
    assert revision_pair_key(102, 101, rmap) == "r101a|r102a"  # sorted
    assert revision_pair_key(101, 999, rmap) is None  # no fake feature
    assert revision_pair_key(101, 101, rmap) is None
    keys = revision_pair_keys([101, 102], rmap)
    assert keys == {(101, 102): "r101a|r102a"}


def test_combo_key_changes_with_revision():
    old = {"101": "r101a", "102": "r102a"}
    new = {"101": "r101b", "102": "r102a"}
    assert revision_pair_key(101, 102, old) != revision_pair_key(101, 102, new)


# --------------------------------------------------------------------------- #
# 6. Golden-decision gate: watermark leakage + manifest provenance
# --------------------------------------------------------------------------- #


def _decisions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "decision_id": ["d1"],
            "match_id": ["m1"],
            "game_index": [1],
            "step": [0],
            "as_of_ts": pd.to_datetime(["2024-06-02 12:00:00+08:00"]),
            "as_of_date": pd.to_datetime(["2024-06-02"]),
            "revision_map": [{"101": "r101b"}],
            "legal_hero_ids": [[101, 102]],
            "feature_watermark": pd.to_datetime(["2024-05-31"]),
            "expert_action": [101],
            "split": ["train"],
            "data_version": ["a" * 64],
            "enactment_buffer_days": [2],
            "enactment_buffer_confidence": [0.9],
            "first_seen_unverified": [True],
            "degraded_hero_ids": [[104]],
            "dataset_quality": ["degraded"],
            "ban_count": [5],
            "sequence_template": ["kpl"],
            "rule_version": ["ban5_blue_first_v1"],
        }
    )


def test_feature_watermark_leakage_is_rejected():
    from kplbp.versioning import validate_bp_decision_asof

    assert validate_bp_decision_asof(_decisions(), raise_on_error=False).ok
    leaky = _decisions()
    leaky.loc[0, "feature_watermark"] = pd.Timestamp("2024-06-03")
    errors = validate_bp_decision_asof(leaky, raise_on_error=False).errors
    assert any("lookahead leakage" in e for e in errors)

    mismatch = _decisions()
    mismatch.loc[0, "as_of_date"] = pd.Timestamp("2024-06-01")
    errors = validate_bp_decision_asof(mismatch, raise_on_error=False).errors
    assert any("disagrees with" in e for e in errors)


def test_validation_tolerates_parquet_ndarray_lists(tmp_path: Path):
    """Regression: raw pd.read_parquet returns ndarray, not list, for list cols."""
    import numpy as np

    from kplbp.versioning import validate_bp_decision_asof

    decisions = _decisions()
    path = tmp_path / "bp_decision_asof.parquet"
    decisions.to_parquet(path, index=False)
    raw = pd.read_parquet(path)  # deliberately bypass read_table normalisation
    assert isinstance(raw.loc[0, "degraded_hero_ids"], np.ndarray)
    report = validate_bp_decision_asof(raw, raise_on_error=False)
    assert report.ok, report.errors
    # content hash must be stable across list vs ndarray representation
    assert compute_data_version({"bp_decision_asof": raw}) == compute_data_version(
        {"bp_decision_asof": decisions}
    )


def test_bp_rule_era_cannot_inherit_a_default_template():
    from kplbp.versioning import validate_bp_decision_asof

    assert validate_bp_decision_asof(_decisions(), raise_on_error=False).ok
    bad = _decisions()
    bad.loc[0, "ban_count"] = 3
    bad.loc[0, "rule_version"] = "ban5_blue_first_v1"  # wrong: 3-ban era
    errors = validate_bp_decision_asof(bad, raise_on_error=False).errors
    assert any("rule_version_unsupported" in e for e in errors)

    good = _decisions()
    good.loc[0, "ban_count"] = 0
    good.loc[0, "sequence_template"] = "unsupported"
    good.loc[0, "rule_version"] = "rule_version_unsupported"
    assert validate_bp_decision_asof(good, raise_on_error=False).ok


def test_manifest_provenance_and_double_hash(tmp_path: Path):
    tables = {"hero_registry": _registry(), "hero_revision": _revisions()}
    manifest = write_manifest(
        tmp_path / "build_manifest.json",
        tables,
        source_files=[],
        watermark="2024-06-02",
        data_version="b" * 64,
        table_data_version=compute_data_version(tables),
        enactment_buffer_days=2,
        enactment_buffer_confidence=0.9,
        base_lag_days=0,
        dataset_quality="degraded",
    )
    assert manifest["data_version"] == "b" * 64
    assert manifest["table_data_version"] == compute_data_version(tables)
    assert verify_manifest(manifest, tables).ok

    decisions = _decisions()
    aligned = dict(manifest)
    aligned["data_version"] = "a" * 64
    aligned["row_counts"] = dict(manifest["row_counts"])
    aligned["row_counts"]["bp_decision_asof"] = 1
    aligned["enactment_buffer_days"] = 2
    assert validate_manifest_alignment(aligned, decisions).ok

    misaligned = dict(aligned)
    misaligned["enactment_buffer_days"] = 3
    errors = validate_manifest_alignment(misaligned, decisions, raise_on_error=False).errors
    assert any("enactment_buffer_days" in e for e in errors)

    # Tampering with a derived table must break table_data_version verification.
    tampered = {k: v.copy() for k, v in tables.items()}
    tampered["hero_revision"].loc[0, "mechanism_break"] = True
    assert any("table_data_version mismatch" in e for e in verify_manifest(manifest, tampered).errors)


def test_parquet_round_trip_preserves_contract_columns(tmp_path: Path):
    path = write_table("hero_registry", _registry(), tmp_path / "hero_registry.parquet")
    back = read_table("hero_registry", path)
    assert list(back.columns) == [
        "hero_id", "hero_name", "first_seen", "aliases", "source",
        "first_seen_source", "first_seen_confidence", "first_seen_status",
        "proxy_first_use_date",
    ]
    assert list(back.hero_id) == [101, 102, 103, 104]
    assert list(back.aliases[0]) == ["a"]
    assert back.loc[back.hero_id == 104, "first_seen"].isna().all()


def test_schema_violation_is_diagnosable():
    bad = _revisions()
    bad.loc[0, "valid_to"] = pd.Timestamp("2020-01-01")
    with pytest.raises(SchemaViolation) as exc:
        validate_hero_revision(bad)
    assert "hero_revision" in str(exc.value)
    assert "must be >" in str(exc.value)
