"""V3 data-layer tests: patch-aligned intervals and per-decision adjustments.

All task/corpus inputs are synthetic and small: no real corpus scan is needed.
Run: python -m pytest tests/test_research_v3_data.py -q
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from research.datasets import validity as validity_mod
from research.datasets.validity import (
    TASK_ROW_MAPPING_HINT,
    VALIDITY_POLICIES,
    _VariantIndex,
    _task_row_key,
    hero_masks_for_tasks,
    resolve_task_adjustments,
    sample_weights_for_tasks,
)
from research.datasets.versioning import VersionLedger, audit_version_drift

HEROES = (105, 106)


def _task(
    decision_id: str,
    *,
    series_id: str = "m1",
    game_index: int = 1,
    battle_id: str | None = None,
    legal: tuple[bool, ...] | None = None,
    heroes: tuple[int, ...] = HEROES,
    as_of_date: str = "2026-02-02",
    with_hero_table: bool = True,
    with_series_id: bool = True,
    meta: dict[str, Any] | None = None,
) -> SimpleNamespace:
    """Minimal DecisionTask stand-in with the attributes V3 reads."""
    kwargs: dict[str, Any] = {
        "spec": SimpleNamespace(split="test"),
        "decision_id": decision_id,
        "as_of_date": as_of_date,
        "legal_mask": np.asarray(legal if legal is not None else (True,) * len(heroes), dtype=bool),
        "state": SimpleNamespace(
            hero_table=SimpleNamespace(hero_ids=heroes) if with_hero_table else None,
            blue_picks=list(heroes), red_picks=[], blue_bans=[], red_bans=[],
        ),
        "game_index": game_index,
        "meta": meta if meta is not None else {},
    }
    if with_series_id:
        kwargs["series_id"] = series_id
    if battle_id is not None:
        kwargs["battle_id"] = battle_id
    return SimpleNamespace(**kwargs)


def _ledger(changes: dict[int, list[tuple[str, str, str]]]) -> VersionLedger:
    """VersionLedger with synthetic change records (date, label, content)."""
    led = VersionLedger()
    led.changes_by_hero = {
        hid: [
            {"date": day, "label": label, "content": content, "direction": 0,
             "version": "V", "changes": 1}
            for day, label, content in rows
        ]
        for hid, rows in changes.items()
    }
    led.last_change = {
        hid: max(rec["date"] for rec in rows) for hid, rows in led.changes_by_hero.items()
    }
    return led


def _variant_index(*, ambiguous: tuple[tuple[str, int], ...] = ()) -> _VariantIndex:
    return _VariantIndex(
        stale_by_battle={"b1": frozenset({105}), "b2": frozenset()},
        stale_by_match_game={("m1", 1): frozenset({105}), ("m2", 1): frozenset()},
        weight_by_battle={"b1": 0.5, "b2": 1.0},
        weight_by_match_game={("m1", 1): 0.5, ("m2", 1): 1.0},
        ambiguous_match_game=frozenset(ambiguous),
        n_rows=2,
    )


# --------------------------------------------------------------------------- #
# 1. patch-aligned intervals
# --------------------------------------------------------------------------- #


def test_intervals_split_on_major_and_merge_non_major() -> None:
    led = _ledger({7: [
        ("2026-01-05", "", "伤害调整"),        # non-major opens the first interval
        ("2026-01-20", "升级", "玩法升级"),    # major starts a new interval
        ("2026-02-02", "平衡", "数值平衡"),    # non-major must merge, not split
        ("2026-03-01", "升级", "定位调整"),    # major starts a new interval
        ("2026-03-10", "增强", "伤害增加"),    # non-major must merge
    ]})
    intervals = led.patch_aligned_intervals(7, buffer_days=0)
    assert [(iv["effective_start"], iv["effective_end"]) for iv in intervals] == [
        ("2026-01-05", "2026-01-19"),
        ("2026-01-20", "2026-02-28"),
        ("2026-03-01", None),
    ]
    assert [iv["source_change_date"] for iv in intervals] == [
        "2026-01-05", "2026-01-20", "2026-03-01",
    ]
    assert [iv["label"] for iv in intervals] == ["", "升级", "升级"]
    assert all(iv["patch_id"] is None for iv in intervals)  # no calendar injected
    # Without major_only, every change date becomes its own interval.
    assert len(led.patch_aligned_intervals(7, buffer_days=0, major_only=False)) == 5
    assert led.patch_aligned_intervals(999, buffer_days=0) == []
    with pytest.raises(ValueError, match="buffer_days"):
        led.patch_aligned_intervals(7, buffer_days=-1)


def test_cosmetic_quality_upgrade_is_not_major() -> None:
    led = _ledger({8: [
        ("2026-01-01", "升级", "英雄品质升级"),  # cosmetic -> non-major
        ("2026-02-01", "", "伤害调整"),          # non-major -> merges
        ("2026-03-01", "升级", "英雄玩法升级"),  # real rework -> splits
    ]})
    intervals = led.patch_aligned_intervals(8, buffer_days=0)
    assert [iv["effective_start"] for iv in intervals] == ["2026-01-01", "2026-03-01"]
    assert intervals[0]["effective_end"] == "2026-02-28"
    assert intervals[0]["source_change_date"] == "2026-01-01"
    assert intervals[0]["label"] == ""  # cosmetic 升级 must not supply a major label


def test_buffer_days_shifts_starts_and_patch_ids() -> None:
    led = _ledger({7: [
        ("2026-01-01", "升级", "玩法升级"),
        ("2026-02-01", "升级", "玩法升级"),
    ]})
    led.patch_of_date = {
        "2026-01-01": 1, "2026-01-08": 2, "2026-02-01": 3, "2026-02-08": 4,
    }
    unbuffered = led.patch_aligned_intervals(7, buffer_days=0)
    buffered = led.patch_aligned_intervals(7, buffer_days=7)
    assert [iv["effective_start"] for iv in unbuffered] == ["2026-01-01", "2026-02-01"]
    assert [iv["patch_id"] for iv in unbuffered] == [1, 3]
    assert [iv["effective_start"] for iv in buffered] == ["2026-01-08", "2026-02-08"]
    assert [iv["effective_end"] for iv in buffered] == ["2026-02-07", None]
    assert [iv["patch_id"] for iv in buffered] == [2, 4]
    assert all(iv["source_change_date"] in ("2026-01-01", "2026-02-01") for iv in buffered)


def test_interval_for_boundaries_and_buffer() -> None:
    led = _ledger({7: [
        ("2026-01-01", "升级", "玩法升级"),
        ("2026-02-01", "升级", "玩法升级"),
    ]})
    # With buffer=0 the previous interval includes the day before the next start.
    assert led.interval_for(7, "2025-12-31", buffer_days=0) is None
    first = led.interval_for(7, "2026-01-31", buffer_days=0)
    assert first is not None and first["source_change_date"] == "2026-01-01"
    second = led.interval_for(7, "2026-02-01", buffer_days=0)
    assert second is not None and second["source_change_date"] == "2026-02-01"
    # With buffer=7 the announcement day still belongs to the old (unknown) era.
    assert led.interval_for(7, "2026-01-01", buffer_days=7) is None
    active = led.interval_for(7, "2026-01-08", buffer_days=7)
    assert active is not None and active["effective_start"] == "2026-01-08"
    assert led.interval_for(999, "2026-02-01") is None


# --------------------------------------------------------------------------- #
# 2. audit with intervals
# --------------------------------------------------------------------------- #


def test_audit_version_drift_adds_interval_counts_and_keeps_legacy_keys() -> None:
    led = _ledger({
        7: [("2020-01-01", "", "伤害调整")],                 # long, open interval
        8: [("2026-02-01", "升级", "玩法升级"),              # 2-day interval
            ("2026-02-03", "升级", "玩法升级")],
        # hero 9 has no recorded history -> outside any known interval
    })
    task = _task("t1", heroes=(7, 8, 9))
    report = audit_version_drift([task], ledger=led, buffer_days=0, min_interval_days=30)
    assert report["use_intervals"] is True
    assert report["n_outside_interval_slots"] == 1
    assert report["n_short_interval_slots"] == 1
    assert report["n_decisions_with_interval_issue"] == 1
    assert report["per_split"]["test"]["n_outside_interval"] == 1
    assert report["per_split"]["test"]["n_short_interval"] == 1
    assert report["per_split"]["test"]["n_interval_issue"] == 1
    assert report["per_decision"] == [{
        "decision_id": "t1", "n_outside_interval": 1, "n_short_interval": 1,
    }]
    for legacy in ("n_decisions", "n_stale_major_slots", "n_recent_change_slots",
                   "recent_change_days", "top_recently_changed_heroes",
                   "mean_patch_distance", "note"):
        assert legacy in report
    assert report["per_split"]["test"]["n"] == 1

    legacy_only = audit_version_drift([task], ledger=led, use_intervals=False)
    assert legacy_only["use_intervals"] is False
    assert legacy_only["n_outside_interval_slots"] == 0
    assert legacy_only["n_short_interval_slots"] == 0
    assert legacy_only["per_decision"] == []
    assert legacy_only["n_decisions"] == 1


# --------------------------------------------------------------------------- #
# 3. dispatcher / corpus providers
# --------------------------------------------------------------------------- #


def test_dispatcher_all_policies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validity_mod, "_load_variant_index", lambda tier: _variant_index())
    tasks = [
        _task("t1", battle_id="b1", legal=(True, True)),
        _task("t2", series_id="m2", legal=(True, False)),
    ]
    assert set(VALIDITY_POLICIES) == {
        "unfiltered", "rework_tier_b", "rework_tier_a", "hero_mask_tier_b", "soft_tier_b",
    }
    for policy in ("unfiltered", "rework_tier_b", "rework_tier_a"):
        result = resolve_task_adjustments(policy, tasks)
        assert result["hero_masks"] is None and result["sample_weights"] is None
        assert "no per-decision adjustment" in result["note"]

    masked = resolve_task_adjustments("hero_mask_tier_b", tasks)
    assert masked["sample_weights"] is None
    assert masked["hero_masks"].shape == (2, 2)
    assert masked["hero_masks"].dtype == np.bool_
    assert masked["hero_masks"].tolist() == [[False, True], [True, False]]
    assert "LEGACY=0" in masked["note"]

    weighted = resolve_task_adjustments("soft_tier_b", tasks)
    assert weighted["hero_masks"] is None
    assert weighted["sample_weights"].shape == (2,)
    assert weighted["sample_weights"].tolist() == [0.5, 1.0]
    with pytest.raises(ValueError, match="unknown validity policy"):
        resolve_task_adjustments("bad_policy", tasks)


def test_providers_use_battle_id_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """A task carrying the unique battle_id is mapped directly, not via series_id."""
    recorded: list[tuple[str, Any]] = []

    def _fake_index(tier: str) -> _VariantIndex:
        assert tier == "tier_b"
        return _variant_index()

    original_lookup = validity_mod._index_lookup

    def _fake_lookup(index: _VariantIndex, task: Any, *, what: str) -> Any:
        recorded.append((what, _task_row_key(task)))
        return original_lookup(index, task, what=what)

    monkeypatch.setattr(validity_mod, "_load_variant_index", _fake_index)
    monkeypatch.setattr(validity_mod, "_index_lookup", _fake_lookup)
    task = _task("t1", battle_id="b2", series_id="m1")  # m1 is stale, b2 is not
    masks = hero_masks_for_tasks([task])
    weights = sample_weights_for_tasks([task])
    assert masks.tolist() == [[True, True]]
    assert weights.tolist() == [1.0]
    assert [key for _, key in recorded] == [("battle_id", "b2"), ("battle_id", "b2")]


# --------------------------------------------------------------------------- #
# 4. loud failure when the mapping is not possible
# --------------------------------------------------------------------------- #


def test_missing_mapping_field_raises_not_implemented(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validity_mod, "_load_variant_index", lambda tier: _variant_index())
    with pytest.raises(NotImplementedError, match="series_id"):
        hero_masks_for_tasks([_task("t1", with_series_id=False)])
    with pytest.raises(NotImplementedError, match="hero_table.hero_ids"):
        hero_masks_for_tasks([_task("t1", battle_id="b1", with_hero_table=False)])


def test_ambiguous_key_raises_not_implemented(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        validity_mod, "_load_variant_index",
        lambda tier: _variant_index(ambiguous=(("m1", 1),)),
    )
    with pytest.raises(NotImplementedError) as exc:
        sample_weights_for_tasks([_task("t1", series_id="m1", game_index=1)])
    message = str(exc.value)
    assert "ambiguous" in message and "battle_id" in message
    assert TASK_ROW_MAPPING_HINT in message
    # Supplying the unique key resolves the ambiguity.
    assert sample_weights_for_tasks([_task("t1", battle_id="b1")]).tolist() == [0.5]


def test_unknown_corpus_key_raises_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validity_mod, "_load_variant_index", lambda tier: _variant_index())
    with pytest.raises(ValueError, match="no games row"):
        hero_masks_for_tasks([_task("t1", series_id="missing", game_index=9)])
