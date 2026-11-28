"""Focused tests for the pre-registered cold-start factorial."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from research.experiments.preflight import _ensure_project_src

_ensure_project_src()

from kplbp.paths import HEROES_PARQUET
from research.experiments.cold_start_factorial import (
    ARM_SPECS,
    BASELINE_CUTOFF,
    CONTRASTS,
    _budget_audit,
    build_arms,
    load_cold_heroes,
    launch_dates_provenance,
    match_old_tasks,
    select_control_heroes,
    stratified_sample,
)
from research.reports.cold_start_factorial import (
    _predictions_to_metrics,
    analyze,
    holm_adjust,
    paired_series_bootstrap,
    render,
    summarize_metrics,
)


def _task(
    decision_id: str,
    *,
    day: str,
    hero: int = 1,
    series: str = "s0",
    phase: str = "pick",
    side: str = "blue",
    game_index: int = 0,
    hand_index: int = 0,
    bo: int = 5,
    ban_count: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        decision_id=decision_id,
        expert_hero_id=hero,
        as_of_date=day,
        series_id=series,
        league_id="league",
        phase=phase,
        side=side,
        game_index=game_index,
        hand_index=hand_index,
        bo=bo,
        ban_count=ban_count,
    )


def _write_launch_csv(path: Path) -> None:
    pd.DataFrame(
        [
            [138, "王维", "2026-09-23", "day", "official_patch_notes", "https://example/138", 0.8],
            [646, "future", "2026-11-17", "day", "official_patch_notes", "https://example/646", 0.8],
            [100, "boundary", "2026-09-01", "day", "official_patch_notes", "https://example/100", 0.8],
            [101, "low", "2026-09-02", "day", "official_patch_notes", "https://example/101", 0.4],
            [102, "unknown", None, "unknown", "unknown", "", np.nan],
            [103, "month", "2026-09", "month", "official_patch_notes", "https://example/103", 0.8],
            [104, "proxy", "2026-09-03", "day", "proxy_first_use", "", 0.8],
        ],
        columns=["hero_id", "hero_name", "launch_date", "date_precision", "source", "source_url", "confidence"],
    ).to_csv(path, index=False, encoding="utf-8")


def test_true_cold_definition_is_strict_and_action_space_scoped(tmp_path: Path) -> None:
    path = tmp_path / "launch.csv"
    _write_launch_csv(path)
    ids, records = load_cold_heroes([138, 100, 101, 102, 103, 104], BASELINE_CUTOFF, path)
    assert ids == (138,)
    assert records[0]["launch_date"] == "2026-09-23"
    assert records[0]["source"] == "official_patch_notes"


def test_launch_date_provenance_hashes_exact_file_bytes(tmp_path: Path) -> None:
    path = tmp_path / "launch.csv"
    _write_launch_csv(path)
    provenance = launch_dates_provenance(path, cutoff=BASELINE_CUTOFF)
    assert provenance["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert provenance["baseline_cutoff_exclusive"] == BASELINE_CUTOFF
    assert provenance["as_of_date"] == "2026-11-30"


def test_current_data_has_exactly_hero_138_as_true_cold() -> None:
    heroes = pd.read_parquet(HEROES_PARQUET)
    ids, records = load_cold_heroes(heroes["hero_id"].tolist(), BASELINE_CUTOFF)
    assert ids == (138,)
    assert records[0]["hero_name"] == "王维"


def test_control_selection_uses_training_only_role_and_support(tmp_path: Path) -> None:
    heroes_path = tmp_path / "heroes.parquet"
    pd.DataFrame(
        [
            {"hero_id": 138, "hero_name": "cold", "role": "mage"},
            {"hero_id": 11, "hero_name": "best", "role": "mage"},
            {"hero_id": 12, "hero_name": "second", "role": "mage"},
            {"hero_id": 13, "hero_name": "third", "role": "mage"},
            {"hero_id": 14, "hero_name": "thin", "role": "mage"},
            {"hero_id": 15, "hero_name": "wrong-role", "role": "warrior"},
        ]
    ).to_parquet(heroes_path, index=False)
    launch_path = tmp_path / "launch.csv"
    pd.DataFrame(
        [
            [138, "2026-09-23", "day", "official_patch_notes", 0.8],
            [11, "2025-01-01", "day", "official_patch_notes", 0.8],
            [12, "2025-01-01", "day", "official_patch_notes", 0.8],
            [13, "2025-01-01", "day", "official_patch_notes", 0.8],
            [14, "2025-01-01", "day", "official_patch_notes", 0.8],
            [15, "2025-01-01", "day", "official_patch_notes", 0.8],
        ],
        columns=["hero_id", "launch_date", "date_precision", "source", "confidence"],
    ).to_csv(launch_path, index=False)
    baseline = [_task(f"b{i}", day="2026-08-01", hero=11) for i in range(120)]
    baseline += [_task(f"b{i}", day="2026-08-01", hero=12) for i in range(120, 220)]
    baseline += [_task(f"b{i}", day="2026-08-01", hero=13) for i in range(220, 320)]
    baseline += [_task(f"b{i}", day="2026-08-01", hero=14) for i in range(320, 330)]
    extension = [_task("cold", day="2026-09-10", hero=138)]
    extension += [_task("e11", day="2026-09-10", hero=11)]
    extension += [_task("e12", day="2026-09-10", hero=12)]
    extension += [_task("e13", day="2026-09-10", hero=13)]
    extension += [_task("e14", day="2026-09-10", hero=14)]
    extension += [_task("e15", day="2026-09-10", hero=15)]
    ids, audit = select_control_heroes(
        [138],
        baseline,
        extension,
        cutoff=BASELINE_CUTOFF,
        heroes_path=heroes_path,
        launch_dates_path=launch_path,
    )
    assert ids == (11, 12, 13)
    assert audit[0]["cold_extension_labels"] == 1
    assert all(row["role"] == "mage" for row in audit[0]["controls"])


def test_all_five_confirmatory_arms_share_budget_updates_and_order_policy() -> None:
    baseline = [_task(f"b{i:02d}", day="2026-08-01", hero=1) for i in range(15)]
    baseline += [_task(f"b{i:02d}", day="2026-08-01", hero=112) for i in range(15, 20)]
    extension = [
        _task("c0", day="2026-09-05", hero=138),
        _task("c1", day="2026-09-06", hero=138),
        _task("o0", day="2026-09-05", hero=112),
        _task("o1", day="2026-09-06", hero=112),
        _task("o2", day="2026-09-07", hero=112),
        _task("o3", day="2026-09-08", hero=112),
    ]
    plans, audit = build_arms(
        baseline,
        baseline + extension,
        [138],
        [112],
        budget=20,
        replacement_slots=4,
        batch_size=4,
        epochs=2,
    )
    confirmatory = [plan for plan in plans.values() if plan.audit["confirmatory"]]
    assert {plan.name for plan in confirmatory} == {
        "baseline",
        "recent_only",
        "cold_only",
        "matched_old_only",
        "full_extension",
    }
    assert all(len(plan.tasks) == 20 for plan in confirmatory)
    assert {plan.audit["actual_updates_including_tail"] for plan in confirmatory} == {10}
    assert {plan.audit["full_updates_floor_ignoring_tail"] for plan in confirmatory} == {10}
    assert {plan.audit["order_policy"] for plan in confirmatory} == {
        "canonical full-corpus index; stable; shuffle_train=False"
    }
    assert audit["cold_extension_labels_c"] == 2
    assert audit["matched_old_extension_labels"] == 2
    assert plans["cold_only"].audit["cropped_oldest_non_target_tasks"] == 2
    assert plans["matched_old_only"].audit["cropped_oldest_non_target_tasks"] == 2
    assert plans["matched_old_only"].audit["control_label_count"] == 7
    assert plans["recent_only"].audit["repeat"]["n_repeated_slots"] == 4
    assert plans["baseline"].audit["repeat"]["n_repeated_slots"] == 0
    assert len(plans["raw_full_extension"].tasks) == 26
    assert plans["raw_full_extension"].audit["confirmatory"] is False


def test_locked_budget_counts_tail_batches_correctly() -> None:
    tasks = [_task("same", day="2026-08-01")] * 44_188
    audit = _budget_audit(tasks, batch_size=32, epochs=8)
    assert audit["batches_per_epoch"] == 1_381
    assert audit["actual_updates_including_tail"] == 11_048
    assert audit["full_updates_floor_ignoring_tail"] == 11_040
    assert audit["tail_batch_size"] == 28


def test_recent_window_deletes_oldest_and_repeats_latest() -> None:
    baseline = [_task(f"b{i:02d}", day=f"2026-08-{i + 1:02d}", hero=1) for i in range(10)]
    extension = [_task("x", day="2026-09-05", hero=138), _task("o", day="2026-09-05", hero=112)]
    plans, _ = build_arms(
        baseline,
        baseline + extension,
        [138],
        [112],
        budget=10,
        replacement_slots=3,
        batch_size=4,
        epochs=1,
        include_raw_full=False,
    )
    ids = [task.decision_id for task in plans["recent_only"].tasks]
    assert ids.count("b07") == 2
    assert ids.count("b08") == 2
    assert ids.count("b09") == 2
    assert "b00" not in ids and "b01" not in ids and "b02" not in ids


def test_context_match_is_one_to_one_and_equal_size() -> None:
    cold = [
        _task("c0", day="2026-09-05", hero=138, game_index=1, hand_index=2),
        _task("c1", day="2026-09-06", hero=138, phase="ban", side="red", hand_index=3),
    ]
    extension = cold + [
        _task("o0", day="2026-09-05", hero=112, game_index=1, hand_index=2),
        _task("o1", day="2026-09-07", hero=523, phase="ban", side="red", hand_index=3),
        _task("o2", day="2026-09-04", hero=112),
    ]
    matched, audit = match_old_tasks(cold, [112, 523], extension)
    assert len(matched) == len(cold) == len(audit)
    assert len({task.decision_id for task in matched}) == len(cold)
    assert all(task.expert_hero_id in {112, 523} for task in matched)
    assert audit[0]["context_mismatches"] == 0
    assert audit[1]["context_mismatches"] == 0


def test_stratified_sample_is_exact_and_reproducible() -> None:
    tasks = [
        _task(f"{year}-{phase}-{side}-{i}", day=f"{year}-09-01", phase=phase, side=side)
        for year in ("2024", "2025", "2026")
        for phase in ("pick", "ban")
        for side in ("blue", "red")
        for i in range(10)
    ]
    a = stratified_sample(tasks, 47, seed=42)
    b = stratified_sample(tasks, 47, seed=42)
    assert len(a) == 47
    assert [task.decision_id for task in a] == [task.decision_id for task in b]
    assert len({task.decision_id for task in a}) == 47
    counts = pd.Series([(task.as_of_date[:4], task.phase, task.side) for task in a]).value_counts()
    assert counts.min() >= 1


def test_contrast_direction_is_treatment_minus_control() -> None:
    by_name = {row["name"]: row for row in CONTRASTS}
    assert by_name["cold_only_minus_matched_old_only"] == {
        "name": "cold_only_minus_matched_old_only",
        "treatment": "cold_only",
        "control": "matched_old_only",
        "role": "primary",
    }
    rows = []
    for seed in (42, 43):
        for series in range(8):
            for arm, top3, nll in (
                ("cold_only", 1.0, 0.2),
                ("matched_old_only", 0.0, 0.8),
            ):
                for decision in range(2):
                    rows.append(
                        {
                            "arm": arm,
                            "seed": seed,
                            "scope": "cold",
                            "is_cold": 1,
                            "decision_id": f"{seed}-{series}-{decision}",
                            "series_id": f"s{series}",
                            "top1": top3,
                            "top3": top3,
                            "nll": nll,
                            "confidence": 0.8 if top3 else 0.2,
                        }
                    )
    long = pd.DataFrame(rows)
    contrast = by_name["cold_only_minus_matched_old_only"]
    top3 = paired_series_bootstrap(long, contrast, "top3", scope="cold", aggregation="micro", n_boot=50)
    nll = paired_series_bootstrap(long, contrast, "nll", scope="cold", aggregation="micro", n_boot=50)
    assert top3["delta"] == pytest.approx(1.0)
    assert top3["favorable_direction"] is True
    assert nll["delta"] == pytest.approx(-0.6)
    assert nll["favorable_direction"] is True
    assert top3["n_series"] == 8


def test_prediction_rank_uses_descending_candidate_order_and_validates_contract() -> None:
    frame = pd.DataFrame(
        [
            {
                "decision_id": "d0",
                "series_id": "s0",
                "expert_hero_id": 138,
                "candidate_ids": [2, 138, 1],
                "scores": [0.7, 0.2, 0.1],
                "ranking": [1, 2, 3],
                "candidate_policy": "full_legal_pool",
                "score_kind": "prob",
            }
        ]
    )
    metrics = _predictions_to_metrics(frame)
    assert metrics.loc[0, "top1"] == 0.0
    assert metrics.loc[0, "top3"] == 1.0
    assert metrics.loc[0, "nll"] == pytest.approx(-math.log(0.2))
    unsorted = frame.copy()
    unsorted.at[0, "scores"] = [0.1, 0.7, 0.2]
    with pytest.raises(ValueError, match="non-increasing"):
        _predictions_to_metrics(unsorted)
    bad_ranking = frame.copy()
    bad_ranking.at[0, "ranking"] = [2, 1, 3]
    with pytest.raises(ValueError, match="ranking"):
        _predictions_to_metrics(bad_ranking)


def test_holm_adjustment_is_monotone_and_family_local() -> None:
    rows = holm_adjust(
        [
            {"name": "a", "p_value": 0.01},
            {"name": "b", "p_value": 0.04},
            {"name": "c", "p_value": 0.03},
        ]
    )
    by_name = {row["name"]: row for row in rows}
    assert by_name["a"]["holm_adjusted_p"] == pytest.approx(0.03)
    assert by_name["c"]["holm_adjusted_p"] == pytest.approx(0.06)
    assert by_name["b"]["holm_adjusted_p"] == pytest.approx(0.06)
    assert all(row["holm_family_size"] == 3 for row in rows)


def _write_mini_archive(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cohort_rows = []
    for i in range(10):
        cohort_rows.append(
            {
                "decision_id": f"d{i}",
                "series_id": f"s{i % 7}",
                "expert_hero_id": 138,
                "is_cold": 1,
            }
        )
    cohort = pd.DataFrame(cohort_rows)
    cohort.to_parquet(root / "cohort.parquet", index=False)
    cohort_hash = hashlib.sha256(
        "\n".join(f"{row['decision_id']}|{row['series_id']}|{row['expert_hero_id']}" for row in cohort_rows).encode("utf-8")
    ).hexdigest()
    protocol = {
        "status": "pre_registered",
        "git_provenance": {"commit": "test", "source_hash": "test"},
        "git_provenance_capture": "pre_run",
        "seeds": [42, 43],
        "batch_size": 32,
        "epochs": 1,
        "n_boot": 20,
        "baseline_cutoff_exclusive": BASELINE_CUTOFF,
        "design": {
            "budget": 512,
            "replacement_slots": 64,
            "cold_extension_labels_c": 31,
            "cold_hero_ids": [138],
            "shared_actual_updates_including_tail": 16,
            "shared_full_updates_floor_ignoring_tail": 16,
            "arms": {
                spec["name"]: {
                    "n_tasks": 512,
                    "batch_size": 32,
                    "epochs": 1,
                    "actual_updates_including_tail": 16,
                    "full_updates_floor_ignoring_tail": 16,
                    "repeat": {"n_repeated_slots": 0},
                    "confirmatory": True,
                }
                for spec in ARM_SPECS
                if spec["confirmatory"]
            },
        },
        "cohort": {
            "n": 10,
            "n_cold": 10,
            "n_cold_series": 7,
            "n_series": 7,
            "sha256": cohort_hash,
        },
    }
    (root / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    run_records = []
    for spec in ARM_SPECS:
        if not spec["confirmatory"]:
            continue
        for seed in protocol["seeds"]:
            path = root / "arms" / spec["name"] / f"seed_{seed}" / "predictions.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = []
            for row in cohort_rows:
                treatment = spec["name"] == "cold_only"
                if treatment:
                    candidate_ids, scores, ranking = [138, 1, 2, 3], [0.7, 0.1, 0.1, 0.1], [1, 2, 3, 4]
                else:
                    candidate_ids, scores, ranking = [1, 2, 3, 138], [0.7, 0.1, 0.1, 0.1], [1, 2, 3, 4]
                rows.append(
                    {
                        "decision_id": row["decision_id"],
                        "series_id": row["series_id"],
                        "expert_hero_id": 138,
                        "candidate_ids": candidate_ids,
                        "scores": scores,
                        "ranking": ranking,
                        "candidate_policy": "full_legal_pool",
                        "score_kind": "prob",
                    }
                )
            pd.DataFrame(rows).to_parquet(path, index=False)
            metadata = {
                "arm": spec["name"],
                "seed": seed,
                "n_train": 512,
                "n_val": 1,
                "n_test": 10,
                "actual_updates_including_tail": 16,
            }
            (path.parent / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            run_records.append(metadata)
    (root / "runs.json").write_text(json.dumps(run_records), encoding="utf-8")


def test_all_scope_includes_cold_decisions() -> None:
    rows = []
    for i in range(4):
        rows.append(
            {
                "arm": "baseline",
                "seed": 42,
                "decision_id": f"d{i}",
                "series_id": f"s{i}",
                "is_cold": int(i == 0),
                "top1": float(i == 0),
                "top3": 1.0,
                "nll": 1.0,
                "confidence": 0.8,
            }
        )
    per_seed, summaries = summarize_metrics(pd.DataFrame(rows))
    all_micro = per_seed[(per_seed.scope == "all") & (per_seed.aggregation == "micro")].iloc[0]
    cold_micro = per_seed[(per_seed.scope == "cold") & (per_seed.aggregation == "micro")].iloc[0]
    assert all_micro["n"] == 4
    assert cold_micro["n"] == 1
    assert all_micro["top3"] == 1.0
    assert any(row["scope"] == "all" and row["n"] == 4 for row in summaries)


def test_report_marks_seven_series_primary_as_underpowered(tmp_path: Path) -> None:
    _write_mini_archive(tmp_path)
    result = analyze(tmp_path, n_boot=50, write=False)
    primary = result["primary"]
    assert primary["n"] == 10
    assert primary["n_series"] == 7
    assert primary["underpowered"] is True
    assert primary["claim_allowed"] is False
    assert "underpowered" in primary["conclusion"]
    assert primary["delta"] == pytest.approx(1.0)
    assert primary["ci"][0] <= primary["delta"] <= primary["ci"][1]
    assert len(result["contrasts"]) == 48


def test_report_n_boot_override_invalidates_confirmatory_claim(tmp_path: Path) -> None:
    _write_mini_archive(tmp_path)
    result = analyze(tmp_path, n_boot=10, write=False)
    assert result["primary"]["analysis_n_boot_override"] is True
    assert result["primary"]["claim_allowed"] is False


def test_bootstrap_marks_zero_or_one_series_as_insufficient() -> None:
    contrast = next(row for row in CONTRASTS if row["role"] == "primary")
    rows = []
    for arm in ("cold_only", "matched_old_only"):
        rows.append(
            {
                "arm": arm,
                "seed": 42,
                "decision_id": "d0",
                "series_id": "only-series",
                "is_cold": 1,
                "top1": float(arm == "cold_only"),
                "top3": float(arm == "cold_only"),
                "nll": 0.2 if arm == "cold_only" else 0.8,
                "confidence": 0.8,
            }
        )
    one = paired_series_bootstrap(
        pd.DataFrame(rows), contrast, "top3", scope="cold", aggregation="micro", n_boot=10
    )
    assert one["bootstrap"] is False
    assert one["n_series"] == 1
    assert one["ci"] == [None, None]
    assert one["p_value"] is None
    zero_long = pd.DataFrame(rows)
    zero_long["is_cold"] = 0
    zero = paired_series_bootstrap(
        zero_long, contrast, "top3", scope="cold", aggregation="micro", n_boot=10
    )
    assert zero["bootstrap"] is False
    assert zero["n_series"] == 0
    assert zero["delta"] is None


def test_report_rejects_incomplete_run_metadata(tmp_path: Path) -> None:
    _write_mini_archive(tmp_path)
    (tmp_path / "runs.json").unlink()
    with pytest.raises(FileNotFoundError, match="runs.json"):
        analyze(tmp_path)


def test_report_renders_actual_budget_and_enriches_launch_provenance(tmp_path: Path) -> None:
    _write_mini_archive(tmp_path)
    result = analyze(tmp_path, write=True)
    assert result["primary"]["n_boot"] == 20
    report = render(result)
    assert "512 tasks" in report
    assert "16 optimizer updates" in report
    assert "seeds 42, 43" in report
    assert "recent-upweight" in report
    assert "44,188 tasks" not in report
    protocol = json.loads((tmp_path / "protocol.json").read_text(encoding="utf-8"))
    provenance = protocol["data_provenance"]["launch_dates"]
    assert provenance["sha256"] == hashlib.sha256(Path(provenance["path"]).read_bytes()).hexdigest()
    assert provenance["baseline_cutoff_exclusive"] == BASELINE_CUTOFF
    assert any(spec["name"] == "recent_only" and "duplicate newest" in spec["label"] for spec in protocol["arm_specs"])
    metadata = json.loads(
        (tmp_path / "arms" / "baseline" / "seed_42" / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["git_provenance"]["commit"] == "test"
    all_metrics = [row for row in result["arm_metrics"] if row["scope"] == "all" and row["aggregation"] == "micro"]
    assert all(row["n"] == 10 for row in all_metrics)
