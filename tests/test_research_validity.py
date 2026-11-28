"""Tests for the dataset validity gate (hero rework / version drift)."""

from __future__ import annotations

import pandas as pd
import pytest

from research.datasets import VALIDITY_POLICIES, audit_validity, resolve_games_path, stale_hero_ids


def test_resolve_games_path_defaults_exist() -> None:
    for policy in ("rework_tier_b", "rework_tier_a", "unfiltered"):
        path = resolve_games_path(policy)
        assert path.exists(), f"{policy} corpus missing: {path}"
    assert "hero_mask_tier_b" in VALIDITY_POLICIES
    with pytest.raises(ValueError):
        resolve_games_path("not_a_policy")


def test_stale_hero_ids_is_strict_about_dates() -> None:
    valid_from = {105: pd.Timestamp("2020-04-29"), 999: pd.Timestamp("2030-01-01")}
    row = pd.Series({
        "date": "2020-04-28",
        "picks_blue": "[105]",
        "picks_red": "[999]",
        "bans_blue": None,
        "bans_red": [999],
    })
    assert stale_hero_ids(row, valid_from) == [105, 999]
    row["date"] = "2020-04-30"
    assert stale_hero_ids(row, valid_from) == [999]


def test_audit_validity_reports_split_specific_staleness() -> None:
    # A single game in 2026-10 whose hero was reworked in 2030 is stale;
    # a second game with only never-reworked heroes is clean.
    games = pd.DataFrame([
        {
            "date": "2026-10-05 19:00:00",
            "picks_blue": [999999],
            "picks_red": [112],  # last major 2016
            "bans_blue": [],
            "bans_red": [],
        },
        {
            "date": "2026-10-06 19:00:00",
            "picks_blue": [112],
            "picks_red": [113],
            "bans_blue": [],
            "bans_red": [],
        },
    ])
    valid_from = {999999: pd.Timestamp("2030-01-01"), 112: pd.Timestamp("2016-08-02"),
                  113: pd.Timestamp("2016-09-27")}
    # Patch the ledger loader to keep the test independent of the real corpus.
    import kplbp.data.hero_reworks as hr

    original = hr.load_valid_from

    def _fake(tier="tier_b", rework_dir=None):
        return valid_from

    hr.load_valid_from = _fake
    try:
        report = audit_validity(games, tier="tier_b")
    finally:
        hr.load_valid_from = original
    assert report["n_games"] == 2
    assert report["n_stale_games"] == 1
    assert report["by_split"]["test"]["n"] == 2
    assert report["by_split"]["test"]["n_stale"] == 1
    assert report["top_stale_heroes"][0]["hero_id"] == 999999
    assert report["meta_rate_asof_leak"] is True


def test_cleaned_corpus_has_no_stale_games_in_test_split() -> None:
    """The real tier_b corpus must actually be clean on the 2026-10 holdout."""
    games = pd.read_parquet(resolve_games_path("rework_tier_b"))
    report = audit_validity(games, tier="tier_b")
    assert report["n_stale_games"] == 0
    assert report["by_split"]["test"]["n"] > 0
