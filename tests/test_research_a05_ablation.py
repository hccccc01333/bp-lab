"""Contract tests for the P1 A05 feature/order ablation runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.experiments.a05_ablation import (
    AGGREGATIONS,
    CONTRASTS,
    ECE_BINS,
    FEATURE_MODES,
    METRICS,
    ORDERS,
    SCHEDULES,
    SEEDS,
    _bootstrap_values,
    _point_value,
    _series_stats,
    _stack_stats,
    analyze,
    arm_id,
    build_plan,
    holm_adjust,
    main,
    make_arms,
    render_report,
    settings_from_args,
)


def _settings(*, smoke: bool = False):
    args = argparse.Namespace(
        smoke=smoke,
        out_dir=Path("unused"),
        seeds=None,
        max_train_tasks=None,
        n_boot=None,
    )
    return settings_from_args(args)


def _long_frame() -> pd.DataFrame:
    rows = []
    arms = [
        ("full", "fixed"),
        ("context_only", "fixed"),
        ("prefix_only", "fixed"),
        ("full", "shuffle"),
        ("context_only", "shuffle"),
        ("prefix_only", "shuffle"),
    ]
    for seed in SEEDS:
        for feature, order in arms:
            for series_index in range(4):
                for decision_index in range(5):
                    # Full is best, context intermediate, prefix worst; shuffle
                    # is slightly worse than fixed.  Values vary by seed/series.
                    base = {"full": 0.8, "context_only": 0.5, "prefix_only": 0.2}[feature]
                    base -= 0.05 if order == "shuffle" else 0.0
                    base += 0.01 * seed + 0.02 * series_index
                    confidence = float(np.clip(base + 0.03 * decision_index, 0.05, 0.95))
                    correct = float(decision_index < 2)
                    rows.append(
                        {
                            "arm_id": arm_id(feature, order, "fixed_8"),
                            "feature_mode": feature,
                            "order": order,
                            "schedule": "fixed_8",
                            "seed": seed,
                            "decision_id": f"d{series_index}-{decision_index}",
                            "series_id": f"s{series_index}",
                            "top1": correct,
                            "top3": float(decision_index < {"full": 4, "context_only": 3, "prefix_only": 2}[feature] - int(order == "shuffle")),
                            "nll": -float(np.log(confidence if correct else (1 - confidence) / 4)),
                            "confidence": confidence,
                        }
                    )
    return pd.DataFrame(rows)


def test_full_matrix_is_cartesian_and_unique() -> None:
    arms = make_arms(_settings())
    assert len(arms) == len(FEATURE_MODES) * len(ORDERS) * len(SCHEDULES)
    assert len({arm.arm_id for arm in arms}) == len(arms)
    assert {arm.feature_mode for arm in arms} == set(FEATURE_MODES)
    assert {arm.order for arm in arms} == set(ORDERS)
    assert {arm.schedule for arm in arms} == set(SCHEDULES)


def test_smoke_plan_is_reduced_and_non_confirmatory() -> None:
    settings = _settings(smoke=True)
    plan = build_plan(settings)
    assert plan["status"] == "smoke_non_confirmatory"
    assert plan["claim_allowed"] is False
    assert plan["matrix"]["n_cells"] == 4
    assert plan["budget"]["seeds"] == [42]
    assert plan["budget"]["max_train_tasks"] == 2000


def test_ece_point_matches_direct_equal_width_formula() -> None:
    frame = pd.DataFrame(
        {
            "series_id": ["a", "a", "b", "b"],
            "top1": [1.0, 0.0, 1.0, 0.0],
            "top3": [1.0, 1.0, 1.0, 0.0],
            "nll": [0.2, 1.0, 0.4, 1.2],
            "confidence": [0.9, 0.8, 0.7, 0.6],
        }
    )
    stats = _series_stats(frame)
    # All confidences fall in distinct bins; micro ECE is the mean absolute
    # confidence-correctness gap across the four decisions.
    expected_micro = float(np.mean(np.abs(frame["confidence"] - frame["top1"])))
    assert _point_value(stats, "ece", "micro") == pytest.approx(expected_micro)
    per_series = frame.groupby("series_id").apply(
        lambda group: float(np.mean(np.abs(group["confidence"] - group["top1"]))),
        include_groups=False,
    )
    assert _point_value(stats, "ece", "series_macro") == pytest.approx(float(per_series.mean()))


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("aggregation", AGGREGATIONS)
def test_single_draw_bootstrap_reproduces_point_value(metric: str, aggregation: str) -> None:
    frame = pd.DataFrame(
        {
            "series_id": ["a", "a", "b", "b", "c"],
            "top1": [1.0, 0.0, 1.0, 0.0, 1.0],
            "top3": [1.0, 1.0, 1.0, 0.0, 1.0],
            "nll": [0.2, 1.0, 0.4, 1.2, 0.1],
            "confidence": [0.9, 0.8, 0.7, 0.6, 0.95],
        }
    )
    stats = _series_stats(frame)
    stacked = _stack_stats([stats, stats])
    seed_draws = np.zeros((1, 2), dtype=int)
    series_draws = np.tile(np.arange(3, dtype=int), (1, 2, 1))
    value = _bootstrap_values(stacked, metric, aggregation, seed_draws, series_draws)[0]
    assert value == pytest.approx(_point_value(stats, metric, aggregation))


def test_hierarchical_bootstrap_selects_outer_seed_before_inner_series() -> None:
    rows = []
    for seed, value in enumerate((1.0, 0.0)):
        for series in range(3):
            rows.append(
                {
                    "series_id": f"s{series}",
                    "top1": value,
                    "top3": value,
                    "nll": 1.0 - value,
                    "confidence": 0.5,
                }
            )
    stats = _stack_stats([_series_stats(pd.DataFrame([row for row in rows if row["top1"] == value])) for value in (1.0, 0.0)])
    seed_draws = np.asarray([[0], [1]], dtype=int)
    series_draws = np.tile(np.arange(3, dtype=int), (2, 1, 1))
    values = _bootstrap_values(stats, "top3", "micro", seed_draws, series_draws)
    np.testing.assert_allclose(values, [1.0, 0.0])


def test_holm_is_monotone_and_within_explicit_family() -> None:
    records = holm_adjust([{"p_value": 0.01}, {"p_value": 0.04}, {"p_value": 0.03}])
    assert [row["holm_adjusted_p"] for row in records] == pytest.approx([0.03, 0.06, 0.06])
    assert all(row["holm_family_size"] == 3 for row in records)


def test_analyze_primary_direction_and_family_contract() -> None:
    settings = _settings()
    settings.n_boot = 50
    result = analyze(_long_frame(), settings)
    primary = result["primary"]
    assert primary["contrast"] == "full_minus_context_only_fixed_order"
    assert primary["treatment"] == "full__fixed__fixed_8"
    assert primary["control"] == "context_only__fixed__fixed_8"
    assert primary["delta"] > 0
    assert primary["favorable_direction"] is True
    expected_family = len(
        [contrast for contrast in CONTRASTS if contrast.get("treatment_schedule", "fixed_8") == "fixed_8"]
    ) * len(METRICS)
    assert primary["holm_family_size"] == expected_family
    assert all(np.isfinite(row["p_value"]) for row in result["contrasts"])
    assert all(row["n_series"] == 4 for row in result["contrasts"])


def test_schedule_contrasts_appear_when_all_schedules_present() -> None:
    frame = _long_frame()
    # Duplicate the fixed_8 rows under the other three schedules so every
    # cross-schedule contrast has both arms and the epoch/early-stop rows
    # appear in the report (regression for the availability-filter bug).
    frames = [frame]
    for schedule in ("fixed_4", "fixed_12", "early_stop"):
        copy = frame.copy()
        copy["schedule"] = schedule
        copy["arm_id"] = copy["arm_id"].str.replace("fixed_8", schedule, regex=False)
        frames.append(copy)
    settings = _settings()
    settings.n_boot = 20
    result = analyze(pd.concat(frames, ignore_index=True), settings)
    names = {row["contrast"] for row in result["contrasts"]}
    assert "fixed_4_minus_fixed_8_full_fixed_order" in names
    assert "fixed_12_minus_fixed_8_full_fixed_order" in names
    assert "early_stop_minus_fixed_8_full_fixed_order" in names


def test_report_renders_primary_without_empty_state() -> None:
    settings = _settings()
    settings.n_boot = 20
    result = analyze(_long_frame(), settings)
    report = render_report(result, build_plan(settings))
    assert "full - context_only" in report
    assert "主终点" in report
    assert "Micro 主分析" in report


def test_default_cli_is_dry_run_and_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "a05"
    assert main(["--out-dir", str(out)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["would_write"] is False
    assert not out.exists()
