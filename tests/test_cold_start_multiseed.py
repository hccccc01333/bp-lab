"""Tests for the multi-seed cold-start paired comparison."""

from __future__ import annotations

from pathlib import Path

import pytest

from research.reports.cold_start_multiseed import (
    A05_EXPERIMENT_ID,
    SEEDS,
    compare_multiseed,
    render,
    summarise,
)


def test_compare_multiseed_against_archives() -> None:
    baseline = (
        Path("reports/research_lab_v4_blind"),
        Path("reports/research_lab_v4_seeds_blind"),
    )
    topup = Path("reports/research_lab_v4_coldstart_seeds")
    if not all((d / A05_EXPERIMENT_ID).exists() for d in baseline) or not (
        topup / A05_EXPERIMENT_ID
    ).exists():
        pytest.skip("cold-start multi-seed archives not present")
    result = compare_multiseed(baseline, topup)
    assert result["seeds"] == list(SEEDS)
    summary = summarise(result)
    assert summary["n_seeds"] == 8
    assert summary["overall_delta_mean"] > 0
    assert summary["cold_delta_mean"] > 0
    # Cold heroes' mean rank must improve on average across seeds.
    assert summary["cold_rank_topup"] < summary["cold_rank_baseline"]
    # At most a couple of seeds can have an overall CI spanning zero.
    assert int(summary["overall_ci_excludes_zero"].split("/")[0]) >= 6
    assert "8 种子" in render(result, summary)
