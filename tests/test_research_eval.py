"""Tests for the reusable benchmark / evaluation module.

Everything uses ``build_benchmark(synthetic=True, ...)`` so the suite never
reads real parquet data.  Synthetic scores prove the pipeline runs; they are
not scientific results.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

import research.benchmarks.coach_prediction.benchmark as benchmark_module
from kplbp.bench.tasks import BuildResult
from research.benchmarks import (
    DATASET_VERSION,
    SPLIT_VERSION,
    build_benchmark,
)
from research.core import (
    Prediction,
    from_prob_vector,
    make_top_k_prior_policy,
    to_prob_vector,
)
from research.evaluation import (
    audit_leakage,
    calibration_report,
    evaluate_policy,
    paired_compare,
)


class _FakeBuilder:
    """Records the resolved corpus path without constructing real tasks."""

    last_path = None

    def __init__(self, games_path=None, heroes_path=None):
        _FakeBuilder.last_path = games_path
        self.hero_ids = (1000, 1001)
        self.table = None
        self.data_cutoff = "fake-cutoff"

    def build(self, spec):
        return BuildResult(
            spec=spec,
            tasks=[],
            data_cutoff="fake-cutoff",
            table=None,
            hero_ids=(1000, 1001),
        )


def _hero_ids(task):
    """Action space of a DecisionTask (lives on the state in this revision)."""
    return tuple(task.state.hero_table.hero_ids)


def _predictions(tasks, *, restrict=None):
    """Expert-favouring predictions, optionally limited to a candidate pool."""
    preds = []
    for task in tasks:
        ids = _hero_ids(task)
        mask = np.asarray(task.legal_mask, dtype=bool)
        probs = mask.astype(np.float64) / int(mask.sum())
        probs[task.expert_index] += 0.9
        probs[~mask] = 0.0
        probs /= probs.sum()
        if restrict is None:
            preds.append(from_prob_vector(probs, ids, mask, latency_ms=0.1))
            continue
        allowed = np.asarray(restrict.allowed(task, probs, ids), dtype=bool) & mask
        positions = np.flatnonzero(allowed)
        values = probs[positions] / probs[positions].sum()
        order = np.argsort(-values, kind="stable")
        positions, values = positions[order], values[order]
        preds.append(
            Prediction(
                candidate_ids=tuple(int(ids[i]) for i in positions),
                scores=tuple(float(x) for x in values),
                ranking=tuple(range(1, len(positions) + 1)),
                latency_ms=0.1,
                candidate_policy=restrict.name,
            )
        )
    return preds


def test_bundle_metadata_and_splits():
    bundle = build_benchmark(synthetic=True, split="test", n_decisions=120, seed=5)
    assert bundle.dataset_version == DATASET_VERSION
    assert bundle.split_version == SPLIT_VERSION
    assert bundle.ruleset == "kpl_global_bp"
    assert bundle.split == "test"
    assert bundle.seed == 5
    assert bundle.eval_tasks is bundle.test
    assert bundle.hero_ids == tuple(bundle.table.hero_ids)
    assert any("synthetic" in w for w in bundle.warnings)
    assert bundle.validity == "synthetic"
    assert bundle.games_path == "synthetic://none"
    assert bundle.n_games_dropped == 0
    assert bundle.validity_audit["meta_rate_asof_leak"] is False
    for name in ("train", "val", "test"):
        assert all(t.spec.split == name for t in bundle.tasks_for(name))


def test_split_date_separation():
    bundle = build_benchmark(synthetic=True, n_decisions=120, seed=7)
    days = {
        name: [date.fromisoformat(t.as_of_date[:10]) for t in bundle.tasks_for(name)]
        for name in ("train", "val", "test")
    }
    assert max(days["train"]) < min(days["val"])
    assert max(days["val"]) < min(days["test"])
    for left, right in (("train", "val"), ("val", "test"), ("train", "test")):
        series_left = {t.series_id for t in bundle.tasks_for(left)}
        series_right = {t.series_id for t in bundle.tasks_for(right)}
        assert not series_left & series_right


def test_legal_support():
    bundle = build_benchmark(synthetic=True, n_decisions=60, seed=11)
    tasks = bundle.eval_tasks
    preds = _predictions(tasks)
    for task, pred in zip(tasks, preds):
        mask = np.asarray(task.legal_mask, dtype=bool)
        assert task.n_actions >= 2
        assert bool(mask[task.expert_index])
        probs = to_prob_vector(pred, _hero_ids(task), legal_mask=mask)
        assert probs.shape == (len(mask),)
        assert np.all(probs >= 0.0)
        assert np.all(probs[~mask] == 0.0)
        assert probs[mask].sum() == pytest.approx(1.0)


def test_candidate_pool_coverage_accounting():
    bundle = build_benchmark(synthetic=True, n_decisions=120, seed=13)
    tasks = bundle.eval_tasks
    full = evaluate_policy(_predictions(tasks), tasks, n_boot=50, seed=3)
    policy = make_top_k_prior_policy(k=5)
    restricted = evaluate_policy(
        _predictions(tasks, restrict=policy),
        tasks,
        candidate_policy=policy,
        n_boot=50,
        seed=3,
    )
    assert full["candidate_coverage"] == pytest.approx(1.0)
    assert restricted["candidate_coverage"] < 1.0
    assert restricted["top3"] < full["top3"]
    assert restricted["candidate_policy"] == policy.name
    assert full["candidate_policy"] == "full_legal_pool"
    for key in (
        "n", "top1", "top3", "top5", "nll", "brier", "ece", "latency_ms_mean",
        "candidate_coverage", "candidate_policy", "per_phase", "per_league",
        "top3_cluster_ci", "warnings",
    ):
        assert key in full
    assert "ci" in full["top3_cluster_ci"]
    assert full["per_phase"] and full["per_league"]


def test_bootstrap_determinism_and_clusters():
    bundle = build_benchmark(synthetic=True, n_decisions=80, seed=17)
    tasks = bundle.eval_tasks
    preds_a = _predictions(tasks)
    preds_b = _predictions(tasks, restrict=make_top_k_prior_policy(k=10))
    first = evaluate_policy(preds_a, tasks, n_boot=200, seed=99)
    second = evaluate_policy(preds_a, tasks, n_boot=200, seed=99)
    assert first["top3_cluster_ci"] == second["top3_cluster_ci"]
    compare_a = paired_compare(preds_a, preds_b, tasks, n_boot=200, seed=99)
    compare_b = paired_compare(preds_a, preds_b, tasks, n_boot=200, seed=99)
    for key in ("delta", "ci", "n_clusters", "sign_test"):
        assert compare_a[key] == compare_b[key]
    assert compare_a["n_clusters"] == len({t.series_id for t in tasks})
    assert compare_a["delta"] > 0.0
    assert compare_a["candidate_policy_a"] == "full_legal_pool"
    assert compare_a["coverage_a"] == pytest.approx(1.0)


def test_leakage_audit_clean_and_corrupted():
    bundle = build_benchmark(synthetic=True, n_decisions=60, seed=19)
    tasks = bundle.train + bundle.val + bundle.test
    clean = audit_leakage(tasks)
    assert clean["verdict"] == "pass"
    assert clean["n"] == len(tasks)
    assert clean["snapshot_lag_violations"] == 0
    assert clean["illegal_expert_violations"] == 0
    assert clean["duplicate_decision_ids"] == 0
    assert clean["split_date_overlaps"] == 0
    assert clean["expert_label_coverage"] == pytest.approx(1.0)

    target = bundle.eval_tasks[0]
    rest = bundle.eval_tasks[1:]
    stale = audit_leakage([replace(target, snapshot_date=target.as_of_date), *rest])
    assert stale["verdict"] == "fail"
    assert stale["snapshot_lag_violations"] == 1

    # Opening actions have a fully legal mask; pick a later decision instead.
    corrupted = next(
        t for t in bundle.eval_tasks if t.n_actions < len(t.legal_mask)
    )
    illegal_index = next(i for i, legal in enumerate(corrupted.legal_mask) if not legal)
    bad_label = audit_leakage(
        [replace(corrupted, expert_index=illegal_index)]
        + [t for t in bundle.eval_tasks if t.decision_id != corrupted.decision_id]
    )
    assert bad_label["verdict"] == "fail"
    assert bad_label["illegal_expert_violations"] == 1
    assert bad_label["expert_label_coverage"] < 1.0


def test_calibration_finite_ece():
    bundle = build_benchmark(synthetic=True, n_decisions=80, seed=23)
    tasks = bundle.eval_tasks
    preds = _predictions(tasks)
    report = calibration_report(preds, tasks)
    assert math.isfinite(report["ece"])
    assert 0.0 <= report["ece"] <= 1.0
    assert report["top_class_ece"] == pytest.approx(report["ece"])
    assert report["n"] == len(tasks)
    assert len(report["bins"]) == report["n_bins"]
    assert sum(b["count"] for b in report["bins"]) == len(tasks)
    assert report["ece"] == pytest.approx(
        evaluate_policy(preds, tasks, n_boot=10, seed=1)["ece"], abs=1e-12
    )


def test_unsupported_rulesets_and_versions():
    with pytest.raises(NotImplementedError, match="custom-room"):
        build_benchmark(ruleset="training_room_bp", synthetic=True)
    with pytest.raises(NotImplementedError, match="ranked/peak"):
        build_benchmark(ruleset="ranked_bp", synthetic=True)
    with pytest.raises(ValueError, match="dataset_version"):
        build_benchmark(dataset_version="not_a_dataset", synthetic=True)
    with pytest.raises(ValueError, match="split_version"):
        build_benchmark(split_version="not_a_split", synthetic=True)


def test_validity_default_and_unfiltered(monkeypatch):
    monkeypatch.setattr(benchmark_module, "TaskBuilder", _FakeBuilder)
    default = build_benchmark(sample_limit=3, seed=1)
    assert default.validity == "rework_tier_b"
    assert "games_valid_tier_b.parquet" in default.games_path
    assert default.n_games_dropped > 0
    assert default.validity_audit["tier"] == "tier_b"
    assert default.validity_audit["meta_rate_asof_leak"] is True
    assert any("meta_rate_asof_leak" in w for w in default.warnings)

    unfiltered = build_benchmark(sample_limit=3, validity="unfiltered")
    assert unfiltered.validity == "unfiltered"
    assert unfiltered.games_path.endswith("games.parquet")
    assert unfiltered.n_games_dropped == 0


def test_custom_games_path_is_not_relabelled(monkeypatch):
    monkeypatch.setattr(benchmark_module, "TaskBuilder", _FakeBuilder)
    bundle = build_benchmark(
        games_path="data/processed/games.parquet",
        validity="rework_tier_b",
        sample_limit=3,
    )
    assert bundle.validity == "custom_path"
    assert "sha256:" in bundle.games_path
    assert any("custom_path" in w for w in bundle.warnings)
    assert bundle.n_games_dropped == 0


def test_unsupported_and_unknown_validity():
    with pytest.raises(NotImplementedError, match="V1 cannot honour"):
        build_benchmark(validity="hero_mask_tier_b")
    with pytest.raises(NotImplementedError, match="sample-weight"):
        build_benchmark(validity="soft_tier_b")
    with pytest.raises(ValueError, match="unknown validity"):
        build_benchmark(validity="bogus")


def test_validity_signals_in_leakage_audit():
    bundle = build_benchmark(synthetic=True, n_decisions=40, seed=29)
    recorded = {
        "by_split": {"train": {"stale_rate": 0.1}, "test": {"stale_rate": 0.2}},
        "meta_rate_asof_leak": True,
        "meta_rate_note": "unlagged corpus rates",
    }
    leak = audit_leakage(bundle.test, validity_audit=recorded)
    assert leak["stale_hero_rate"] == pytest.approx({"train": 0.1, "test": 0.2})
    assert leak["stale_hero_rate_basis"] == "validity_audit_games"
    assert leak["meta_rate_asof_leak"] is True
    assert any("meta_rate_asof_leak" in w for w in leak["warnings"])
    assert leak["verdict"] == "pass"
    assert bundle.validity_audit["meta_rate_asof_leak"] is False
