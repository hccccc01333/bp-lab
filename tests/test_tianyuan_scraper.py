"""Offline tests for the Tianyuan scraper and normalizer."""

from __future__ import annotations

import json

import pandas as pd

from kplbp.data.tianyuan_normalize import normalize_snapshot
from kplbp.data.tianyuan_scraper import build_tasks


def test_build_tasks_covers_core_sections():
    heroes = [{"id": 646, "name": "刀锋宝贝"}]
    tasks = build_tasks("2026-11-19", heroes, include_deep=False)
    names = {t.name for t in tasks}
    for expected in (
        "allheroes",
        "combined",
        "bp",
        "analysis_full",
        "adjustments",
        "highlights",
        "behavior",
        "period",
        "equip",
        "skin",
        "jungle_route",
        "trends_m5",
        "trends_skill",
        "trends_position",
        "trends_skin",
        "trends_equipment",
    ):
        assert expected in names
    assert all("_soft" not in t.url and "_key" not in t.url for t in tasks)
    assert all("heroId=646" in t.url or t.hero_id is None for t in tasks)


def test_position_variants_mode_only_adds_per_position_tasks():
    heroes = [{"id": 646, "name": "刀锋宝贝"}]
    base = build_tasks("2026-11-19", heroes, include_deep=False)
    pos = build_tasks("2026-11-19", heroes, include_deep=False, position_variants=True)
    added = {t.name for t in pos} - {t.name for t in base}
    assert len(added) == 17  # skill 0-4 + equip/skin 0-5
    assert all(t.name.endswith(tuple(f"_p{i}" for i in range(6))) for t in pos if t.name in added)
    assert not any(t.name.startswith("power_") for t in pos)


def test_stale_hero_detection():
    import pandas as pd

    from kplbp.data.hero_reworks import stale_heroes

    row = pd.Series(
        {
            "date": pd.Timestamp("2024-01-01"),
            "picks_blue": [105, 106],
            "picks_red": [107, 108],
            "bans_blue": [109],
            "bans_red": [110],
        }
    )
    valid_from = {105: pd.Timestamp("2025-01-01"), 106: pd.Timestamp("2023-01-01")}
    assert stale_heroes(row, valid_from) == [105]


def test_normalize_snapshot_writes_core_tables(tmp_path):
    snapshot = tmp_path / "raw" / "2026-11-19"
    (snapshot / "heroes" / "646").mkdir(parents=True)
    (snapshot / "global").mkdir()
    (snapshot / "heroes.json").write_text(
        json.dumps([{"id": 646, "name": "刀锋宝贝", "roles": "打野", "avatarUrl": "x"}]),
        encoding="utf-8",
    )

    def write(rel, data):
        (snapshot / rel).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    write("heroes/646/combined.json", {"heroId": 646, "positions": {"3": {"pickRate": 90, "winRate": 47}}})
    write(
        "heroes/646/bp.json",
        {
            "heroId": 646,
            "overallStats": {"totalWinRate": 40, "blueSideWinRate": 38, "redSideWinRate": 42},
            "banStats": {"totalBanRate": 1.2},
            "pickOrderStats": [{"slotLabel": "蓝方1楼", "winRate": 40, "pickRate": 5}],
            "banOrderStats": [{"slotLabel": "蓝方1楼", "banRate": 0.1}],
        },
    )
    write(
        "heroes/646/analysis_full.json",
        {"counters": [{"heroName": "米莱狄", "totalMatches": 15, "advantageIndex": 12.5}]},
    )
    write("heroes/646/adjustments.json", {"adjustments": []})
    write("heroes/646/trends_m5.json", {"trends": [{"date": "2026-11-19", "winRate": 45, "pickRate": 17}]})

    out = normalize_snapshot(snapshot, tmp_path / "out" / "2026-11-19")
    assert (out / "summary.csv").exists()
    assert (out / "raw_catalog.jsonl").exists()
    summary = pd.read_csv(out / "summary.csv")
    assert summary.loc[0, "total_win_rate"] == 40
    assert summary.loc[0, "n_counters"] == 1
    assert pd.read_csv(out / "bp_slots.csv").shape[0] == 2
    assert pd.read_csv(out / "position_stats.csv").shape[0] == 1
