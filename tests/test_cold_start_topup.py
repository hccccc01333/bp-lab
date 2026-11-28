"""Tests for the cold-start top-up experiment wiring and comparison."""

from __future__ import annotations

from pathlib import Path

import pytest

from research.experiments.cold_start_topup import TOPUP_WINDOWS, make_topup_cfg
from research.experiments.registry import ExperimentRegistry
from research.reports.cold_start_compare import compare, render


def test_topup_cfg_is_blind_safe() -> None:
    reg = ExperimentRegistry()
    base = dict(reg.get("A05"))
    base["max_train_tasks"] = 50000
    cfg = make_topup_cfg(base)
    # Train strictly before the blind test; test window unchanged.
    assert TOPUP_WINDOWS["train"][1] == "2026-10-20"
    assert TOPUP_WINDOWS["test"] == ("2026-11-01", "2026-12-01")
    assert cfg["blind_test"] is True
    assert cfg["meta_rate_mode"] == "asof_full"
    assert cfg["as_of_date"] == "2026-11-30"
    assert cfg["rolling_origin"] == "NOV_BLIND"  # known label; windows drive behavior


def test_compare_against_archived_blind_prediction() -> None:
    baseline = Path("reports/research_lab_v4_blind/BP-A-REC-005/seed_42/predictions.parquet")
    topup = Path("reports/research_lab_v4_coldstart/BP-A-REC-005/seed_42/predictions.parquet")
    if not baseline.exists() or not topup.exists():
        pytest.skip("cold-start archives not present in this checkout")
    r = compare(baseline, topup)
    assert r["overall"]["n"] == 880
    assert r["cold_heroes"]["n"] == 33
    assert r["cold_heroes"]["topup_mean_rank"] < r["cold_heroes"]["baseline_mean_rank"]
    # Control heroes must move much less than cold heroes (negative control).
    cold_shift = abs(r["cold_heroes"]["topup_mean_rank"] - r["cold_heroes"]["baseline_mean_rank"])
    control_shift = abs(r["control_heroes"]["topup_mean_rank"] - r["control_heroes"]["baseline_mean_rank"])
    assert cold_shift > control_shift
    assert "冷启动新英雄" in render(r)
