"""滚动 golden dataset / adapter / gate 的单元自检。

运行： python -m pytest tests/test_versioning_rolling.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kplbp.versioning import adapter, rolling  # noqa: E402


def _game(
    battle_id: str,
    date: str,
    *,
    picks=(1, 2, 3, 4, 5),
    bans=(11, 12, 13, 14),
    ban_count: int = 4,
    blue_first: bool = True,
    bo: int = 5,
    game_index: int = 1,
    match_id: str | None = None,
) -> dict:
    blue_picks, red_picks = list(picks), [6, 7, 8, 9, 10]
    blue_bans, red_bans = list(bans), [15, 16, 17, 18]
    if ban_count == 5:
        blue_bans = blue_bans + [19]
        red_bans = red_bans + [20]
    if not blue_first:
        blue_picks, red_picks = red_picks, blue_picks
        blue_bans, red_bans = red_bans, blue_bans
    return {
        "battle_id": battle_id,
        "match_id": match_id or f"m-{battle_id}",
        "date": pd.Timestamp(date),
        "game_index": game_index,
        "ban_count": ban_count,
        "bo": bo,
        "first_pick_team1": bool(blue_first),
        "last_pick_team1": not bool(blue_first),
        "blue_has_first_pick": bool(blue_first),
        "blue_is_team1": True,
        "series_score_blue_before": game_index - 1,
        "series_score_red_before": 0,
        "picks_blue": blue_picks,
        "picks_red": red_picks,
        "bans_blue": blue_bans,
        "bans_red": red_bans,
    }


def _games(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def _registry(*rows: dict) -> pd.DataFrame:
    cols = ["hero_id", "hero_name", "first_seen", "first_seen_status",
            "first_seen_source", "first_seen_confidence", "proxy_first_use_date"]
    return pd.DataFrame(list(rows), columns=cols)


def _known(hid: int, date: str) -> dict:
    return {
        "hero_id": hid, "hero_name": f"hero{hid}", "first_seen": pd.Timestamp(date),
        "first_seen_status": "known", "first_seen_source": "camp",
        "first_seen_confidence": 1.0, "proxy_first_use_date": pd.Timestamp(date),
    }


def _unknown(hid: int) -> dict:
    return {
        "hero_id": hid, "hero_name": f"hero{hid}", "first_seen": pd.NaT,
        "first_seen_status": "unknown", "first_seen_source": "unknown",
        "first_seen_confidence": 0.0, "proxy_first_use_date": None,
    }


# --------------------------------------------------------------------------- #
# 1. strict as-of / 2. lag_days
# --------------------------------------------------------------------------- #


def test_asof_meta_excludes_future_games(tmp_path: Path):
    games = _games(
        _game("past", "2024-01-10 18:00:00", picks=(1, 2, 3, 4, 5)),
        _game("future", "2024-06-01 18:00:00", picks=(999, 2, 3, 4, 5)),
    )
    table = adapter.asof_hero_table(
        [1, 999], "2024-06-01 18:00:00", games, tmp_path,
        lag_days=1, meta_window_days=365,
    )
    assert 1 in table.hero_ids and 999 in table.hero_ids
    assert table.raw_pick_rate[table.hero_ids.index(1)] == pytest.approx(1.0)
    assert table.raw_pick_rate[table.hero_ids.index(999)] == 0.0
    assert table.n_games_used == 1
    assert table.feature_watermark == pd.Timestamp("2024-01-10 18:00:00")


def test_lag_days_changes_feature_window(tmp_path: Path):
    games = _games(
        _game("d0", "2024-05-30 18:00:00"),
        _game("d1", "2024-05-31 18:00:00"),
    )
    kw = dict(as_of="2024-06-01 18:00:00", meta_window_days=365)
    lag0 = adapter.asof_hero_table([1], kw["as_of"], games, tmp_path, lag_days=0, meta_window_days=365)
    lag1 = adapter.asof_hero_table([1], kw["as_of"], games, tmp_path, lag_days=1, meta_window_days=365)
    assert lag0.n_games_used == 2
    assert lag1.n_games_used == 1
    wm0 = adapter.asof_feature_watermark(games, kw["as_of"], 0)
    wm1 = adapter.asof_feature_watermark(games, kw["as_of"], 1)
    assert wm0 == pd.Timestamp("2024-05-31 18:00:00")
    assert wm1 == pd.Timestamp("2024-05-30 18:00:00")
    assert wm1 < pd.Timestamp("2024-06-01 18:00:00") - pd.Timedelta(days=1)


# --------------------------------------------------------------------------- #
# 3. launch-date three states
# --------------------------------------------------------------------------- #


def test_legal_mask_blocks_known_future_and_keeps_unknown_degraded():
    registry = _registry(
        _known(1, "2020-01-01"), _known(2, "2025-01-01"), _unknown(3),
    )
    revisions = pd.DataFrame(columns=["hero_id", "revision_id", "valid_from", "valid_to"])
    mask = adapter.asof_legal_mask(
        np.ones(3, dtype=bool), [1, 2, 3], "2024-06-01", registry, revisions,
    )
    assert mask.tolist() == [True, False, True]
    assert 2 in mask.blocked_hero_ids
    assert 3 in mask.degraded_hero_ids
    assert mask.first_seen_unverified is True
    assert mask.dataset_quality == "degraded"


def test_legal_mask_exclude_unverified_is_sensitivity_only():
    registry = _registry(_known(1, "2020-01-01"), _unknown(2))
    revisions = pd.DataFrame(columns=["hero_id", "revision_id", "valid_from", "valid_to"])
    relaxed = adapter.asof_legal_mask(
        np.ones(2, dtype=bool), [1, 2], "2024-06-01", registry, revisions,
    )
    strict = adapter.asof_legal_mask(
        np.ones(2, dtype=bool), [1, 2], "2024-06-01", registry, revisions,
        exclude_unverified=True,
    )
    assert relaxed.tolist() == [True, True]
    assert strict.tolist() == [True, False]


# --------------------------------------------------------------------------- #
# 4. data_version determinism
# --------------------------------------------------------------------------- #


def test_known_launch_exclusion_and_conflict_guard():
    registry = _registry(
        _known(1, "2020-01-01"),       # live long before the decision
        _known(2, "2025-01-01"),       # genuinely not live yet -> exclude
        {
            "hero_id": 3, "hero_name": "conflict", "first_seen": pd.Timestamp("2025-06-01"),
            "first_seen_status": "known", "first_seen_source": "camp",
            "first_seen_confidence": 1.0,
            "proxy_first_use_date": pd.Timestamp("2020-01-01"),  # used in 2020 games
        },
    )
    revisions = pd.DataFrame(columns=["hero_id", "revision_id", "valid_from", "valid_to"])
    details = adapter._pool_details(
        [1, 2, 3], "2024-06-01", registry, revisions, use_asof_module=False,
        proxy={3: pd.Timestamp("2020-01-01")},
    )
    assert details.legal_hero_ids == [1, 3]
    assert details.quarantined_hero_ids == [2]
    assert details.conflicted_launch_hero_ids == [3]
    assert details.dataset_quality == "degraded"

    # Same guard through the public mask API (which delegates to asof.py).
    mask = adapter.asof_legal_mask(
        np.ones(3, dtype=bool), [1, 2, 3], "2024-06-01", registry, revisions,
    )
    assert mask.tolist() == [True, False, True]
    assert mask.conflicted_launch_hero_ids == [3]


def test_launch_dates_source_changes_data_version(tmp_path: Path, monkeypatch):
    games = _games(_game("a", "2024-01-10 18:00:00"))
    games.attrs["source_path"] = str(tmp_path / "games.parquet")
    vdir = tmp_path / "versioning"
    vdir.mkdir()
    root = tmp_path / "root"
    (root / "data/external/hero_launch_dates").mkdir(parents=True)
    launch = root / "data/external/hero_launch_dates/hero_launch_dates.csv"
    launch.write_text("hero_id,launch_date\n1,2020-01-01\n", encoding="utf-8")
    monkeypatch.setattr(rolling, "_project_root", lambda: root)
    base = dict(
        camp_dir=None, adjustments=None, details=None, games=games,
        versioning_dir=vdir, as_of="2024-02-01", lag_days=1, publish=False,
    )
    v1 = rolling.build_rolling(**base)["data_version"]
    launch.write_text("hero_id,launch_date\n1,2020-01-01\n2,2021-01-01\n", encoding="utf-8")
    v2 = rolling.build_rolling(**base)["data_version"]
    assert v1 != v2


def test_data_version_deterministic_and_sensitive_to_inputs(tmp_path: Path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("v1", encoding="utf-8")
    b.write_text("code", encoding="utf-8")
    inputs = {"src": a, "games": tmp_path / "missing.parquet"}
    v1 = rolling.compute_data_version(inputs, [b])
    v2 = rolling.compute_data_version(inputs, [b])
    assert v1 == v2 and len(v1) == 64
    a.write_text("v2", encoding="utf-8")
    assert rolling.compute_data_version(inputs, [b]) != v1
    b.write_text("code2", encoding="utf-8")
    assert rolling.compute_data_version({"src": a}, [b]) != rolling.compute_data_version({"src": a}, [a])


# --------------------------------------------------------------------------- #
# 5. golden dataset: rule versions / as-of gate / durability
# --------------------------------------------------------------------------- #


def test_golden_dataset_records_rule_version_and_skips_unsupported(tmp_path: Path):
    games = _games(
        _game("seed", "2024-01-01 18:00:00", ban_count=4),
        _game("old", "2024-01-10 18:00:00", ban_count=5, blue_first=False),
        _game("modern", "2024-01-11 18:00:00", ban_count=4),
        _game("weird", "2024-01-12 18:00:00", ban_count=3),
    )
    out = tmp_path / "bp_decision_asof.parquet"
    result = adapter.build_golden_dataset(
        games, "2024-02-01", tmp_path / "versioning", out, lag_days=1,
    )
    assert result["gate"] == "PASS"
    df = pd.read_parquet(out)
    assert len(df) == result["n_rows"] > 0
    assert set(df["ban_count"]) == {4, 5}
    assert df["rule_version"].str.contains("ban3").sum() == 0
    assert any("redfirst" in v for v in df["rule_version"])
    assert result["n_rule_unsupported"] == 1
    assert "dataset_quality" in df.columns and "first_seen_unverified" in df.columns
    assert df["dataset_quality"].eq("degraded").all()
    assert df["data_version"].nunique() == 1


def test_golden_dataset_hard_blocks_on_watermark_leakage(tmp_path: Path, monkeypatch):
    games = _games(
        _game("a", "2024-01-10 18:00:00"),
        _game("b", "2024-01-11 18:00:00"),
    )
    monkeypatch.setattr(
        adapter, "_watermark_from_times",
        lambda *_a, **_k: pd.Timestamp("2024-01-11 18:00:00"),
    )
    result = adapter.build_golden_dataset(
        games, "2024-02-01", tmp_path / "versioning", None, lag_days=1,
    )
    assert result["gate"] == "BLOCK"
    assert any(r.startswith("watermark_leakage") for r in result["gate_reasons"])
    assert result["n_leakage_rows"] > 0


def test_publish_block_leaves_previous_version_untouched(tmp_path: Path):
    games = _games(_game("a", "2024-01-10 18:00:00"))
    versioning = tmp_path / "versioning"
    result = rolling.build_rolling(
        camp_dir=None, adjustments=None, details=None, games=games,
        versioning_dir=versioning, as_of="2024-02-01", lag_days=1, publish=True,
    )
    assert result["status"] == "blocked"
    assert not (versioning / "build_manifest.json").exists()
    assert not (versioning / "published" / "data_version").exists()
    assert result["rollback_data_version"] is None


def test_repeated_build_is_noop(tmp_path: Path):
    games = _games(_game("a", "2024-01-10 18:00:00"))
    versioning = tmp_path / "versioning"
    dry = rolling.build_rolling(
        camp_dir=None, adjustments=None, details=None, games=games,
        versioning_dir=versioning, as_of="2024-02-01", lag_days=1, publish=False,
    )
    versioning.mkdir(parents=True, exist_ok=True)
    (versioning / "build_manifest.json").write_text(
        json.dumps({"data_version": dry["data_version"], "contract_version": "1.0.0"}),
        encoding="utf-8",
    )
    published = versioning / "published" / "data_version"
    published.parent.mkdir(parents=True, exist_ok=True)
    published.write_text(dry["data_version"] + "\n", encoding="utf-8")
    again = rolling.build_rolling(
        camp_dir=None, adjustments=None, details=None, games=games,
        versioning_dir=versioning, as_of="2024-02-01", lag_days=1, publish=False,
    )
    assert again["status"] == "unchanged"
    assert again["data_version"] == dry["data_version"]


# --------------------------------------------------------------------------- #
# 6. combo stats / version-aware pair keys
# --------------------------------------------------------------------------- #


def test_pair_stats_and_revision_pair():
    games = _games(
        _game("a", "2024-01-10 18:00:00", picks=(1, 2, 3, 4, 5)),
        _game("b", "2024-01-11 18:00:00", picks=(1, 2, 3, 4, 5)),
    )
    stats = adapter.asof_pair_stats(games, "2024-02-01", lag_days=1, window_days=365)
    assert stats.n_games == 2
    assert stats.co_pick_rate(1, 2) == pytest.approx(1.0)
    assert stats.co_ban_rate(11, 12) == pytest.approx(1.0)
    assert stats.co_pick_rate(1, 999) == 0.0
    assert adapter.revision_pair({1: "r1", "2": "r2"}, 1, 2) == ("r1", "r2")
    assert adapter.revision_pair({}, 1, 2) == ("unknown", "unknown")
    assert adapter.pair_feature_key({"1": "r1", 2: "r2"}, 1, 2) == "r1|r2"


def test_golden_uses_injected_authoritative_data_version(tmp_path: Path):
    """Regression: golden.data_version must equal the manifest's authoritative dv.

    Previously the golden builder recomputed its own hash with a different
    schema than ingest's manifest, so every build produced a mismatch.  The
    rolling pipeline now injects the authoritative dv; this test locks that
    the builder honours it for every row.
    """
    games = _games(
        _game("seed", "2024-01-01 18:00:00", ban_count=4),
        _game("a", "2024-01-10 18:00:00", ban_count=4),
    )
    out = tmp_path / "bp_decision_asof.parquet"
    authoritative = "a" * 64  # stand-in for ingest's manifest data_version
    result = adapter.build_golden_dataset(
        games, "2024-02-01", tmp_path / "versioning", out, lag_days=1,
        data_version=authoritative,
    )
    assert result["data_version"] == authoritative
    df = pd.read_parquet(out)
    assert len(df) > 0
    assert df["data_version"].nunique() == 1
    assert df["data_version"].iloc[0] == authoritative
    assert adapter.pair_feature_key({}, 1, 2) is None
