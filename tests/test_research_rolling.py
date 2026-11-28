"""Formal rolling-origin / blind-test orchestration tests.

Synthetic mode is used wherever possible: none of these scores is a scientific
result.  The tests only prove provenance, window discipline and archive layout.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from kplbp.bench.tasks import DEFAULT_SPLIT_WINDOWS
from research.benchmarks import build_benchmark
from research.benchmarks.coach_prediction.benchmark import (
    _blind_as_of_check,
    split_windows_scope,
)
from research.benchmarks.rolling import (
    NOV_BLIND,
    ROLLING_ORIGINS,
    build_rolling_benchmark,
)
from research.core import from_prob_vector
from research.evaluation import audit_leakage, evaluate_policy
from research.experiments import ExperimentRegistry, preflight
from research.experiments.runner import run_experiment, run_multi_seed

ARCHIVE_FILES = {
    "config.yaml",
    "metrics.json",
    "predictions.parquet",
    "model_metadata.json",
    "comparison.md",
}


def _uniform_predictions(tasks: Any) -> list[Any]:
    """Deterministic uniform-over-legal arm for regression metrics."""
    out = []
    for task in tasks:
        ids = tuple(int(h) for h in task.state.hero_table.hero_ids)
        mask = np.asarray(task.legal_mask, dtype=bool)
        probs = mask.astype(np.float64) / int(mask.sum())
        out.append(from_prob_vector(probs, ids, mask, latency_ms=0.1))
    return out


def test_origins_chronological_and_non_overlapping() -> None:
    assert list(ROLLING_ORIGINS) == ["R1", "R2", "R3", "FINAL"]
    starts: list[str] = []
    for name, origin in ROLLING_ORIGINS.items():
        windows = origin.split_windows
        assert origin.name == name
        assert origin.description
        assert windows["train"][1] <= windows["val"][0]
        assert windows["val"][1] <= windows["test"][0]
        assert origin.as_of_dates["train"] < origin.as_of_dates["val"]
        assert origin.as_of_dates["val"] < origin.as_of_dates["test"]
        starts.append(str(windows["test"][0]))
    assert starts == sorted(starts)
    assert ROLLING_ORIGINS["FINAL"].split_windows["test"] == DEFAULT_SPLIT_WINDOWS["test"]
    assert NOV_BLIND.split_windows["test"][0] >= "2026-11-01"
    assert NOV_BLIND.as_of_dates["test"] == "2026-11-30"


def test_custom_windows_respected_and_recorded() -> None:
    windows = ROLLING_ORIGINS["R1"].split_windows
    bundle = build_rolling_benchmark(
        "R1", synthetic=True, n_decisions=12, seed=5
    )
    assert bundle.rolling_origin == "R1"
    assert bundle.split_windows["train"] == windows["train"]
    assert bundle.split_windows["test"] == windows["test"]
    for split in ("train", "val", "test"):
        lo, hi = windows[split]
        days = [str(t.as_of_date)[:10] for t in bundle.tasks_for(split)]
        assert days
        assert all(lo is None or day >= lo for day in days)
        assert all(hi is None or day < hi for day in days)
        assert all(t.spec.split == split for t in bundle.tasks_for(split))
        assert bundle.validity_audit["by_split"][split]["n"] == len(days)
    # The shared kernel mapping is restored, never left on R1 windows.
    assert DEFAULT_SPLIT_WINDOWS["test"] == ("2026-10-01", "2026-11-01")


def test_default_bundle_bit_identical() -> None:
    plain = build_benchmark(synthetic=True, n_decisions=24, seed=42)
    explicit = build_benchmark(
        synthetic=True,
        n_decisions=24,
        seed=42,
        split_windows=None,
        eval_games_path=None,
        rolling_origin="FINAL",
        blind_test=False,
    )
    for split in ("train", "val", "test"):
        assert [t.decision_id for t in plain.tasks_for(split)] == [
            t.decision_id for t in explicit.tasks_for(split)
        ]
        assert [t.as_of_date for t in plain.tasks_for(split)] == [
            t.as_of_date for t in explicit.tasks_for(split)
        ]
        assert [t.snapshot_date for t in plain.tasks_for(split)] == [
            t.snapshot_date for t in explicit.tasks_for(split)
        ]
    first = evaluate_policy(
        _uniform_predictions(plain.test), plain.test, n_boot=50, seed=7
    )
    second = evaluate_policy(
        _uniform_predictions(explicit.test), explicit.test, n_boot=50, seed=7
    )
    assert first["top3"] == second["top3"]
    assert first["top3_cluster_ci"] == second["top3_cluster_ci"]
    # Fixed regression value: changing default build behaviour breaks this line.
    assert first["top3"] == pytest.approx(0.0)


def test_runner_records_origin_and_multiseed_summaries(tmp_path: Path) -> None:
    cfg = ExperimentRegistry().get("A01")
    windows = ROLLING_ORIGINS["R2"]
    cfg["rolling_origin"] = windows.name
    cfg["split_windows"] = dict(windows.split_windows)
    cfg["as_of_date"] = windows.as_of_dates["test"]
    cfg["max_train_tasks"] = 50000
    summary = run_multi_seed(
        cfg, [41, 42], out_dir=tmp_path, synthetic=True, sample=30, n_boot=50
    )
    eid = cfg["experiment_id"]
    stored = json.loads((tmp_path / eid / "multi_seed_summary.json").read_text("utf-8"))
    assert summary == stored
    assert stored["n_seeds"] == 2
    assert stored["seeds"] == [41, 42]
    assert stored["protocol"]["rolling_origin"] == "R2"
    assert stored["protocol"]["max_train_tasks"] == 50000
    stats = stored["values"]["top3"]
    assert stats["n"] == 2 and stats["mean"] is not None
    assert stats["sd"] is not None and stats["min"] <= stats["max"]
    assert not (tmp_path / eid / "metrics.json").exists()  # flat archive untouched

    for seed in (41, 42):
        record_dir = tmp_path / eid / f"seed_{seed}"
        assert {p.name for p in record_dir.iterdir()} == ARCHIVE_FILES
        metrics = json.loads((record_dir / "metrics.json").read_text("utf-8"))
        assert metrics["seed"] == seed
        assert metrics["rolling_origin"] == "R2"
        assert metrics["seeds_planned"] == [41, 42]
        assert metrics["max_train_tasks"] == 50000
        assert metrics["leakage_audit"]["verdict"] == "pass"
        metadata = json.loads((record_dir / "model_metadata.json").read_text("utf-8"))
        assert metadata["rolling_origin"] == "R2"
        assert metadata["seeds_planned"] == [41, 42]
        assert metadata["eval_games_path"] == ""

    # The paired-vs-A01 block is populated for a real arm (A01 baseline).
    a02 = ExperimentRegistry().get("A02")
    a02["rolling_origin"] = "FINAL"
    a02["max_train_tasks"] = 50000
    # Generate the actual held-out A01 archive for the same seed/protocol.  A
    # missing archive must not trigger fresh-fit on the evaluation tasks.
    a01_cfg = dict(a02)
    a01_cfg["experiment_id"] = "BP-A-REC-001"
    a01_cfg["experiment_key"] = "A01"
    a01_cfg["algorithm"] = "frequency"
    a01_cfg["baseline"] = "uniform_legal"
    for seed in (41, 42):
        seeded_a01 = dict(a01_cfg, seed=seed)
        a01_record = run_experiment(
            seeded_a01,
            out_dir=tmp_path,
            synthetic=True,
            sample=24,
            n_boot=50,
            record_dir=tmp_path / "BP-A-REC-001" / f"seed_{seed}",
        )
        assert a01_record["status"] == "ok", a01_record["failure_reason"]
    paired = run_multi_seed(
        a02, [41, 42], out_dir=tmp_path, synthetic=True, sample=24, n_boot=50
    )
    block = paired["paired_vs_a01"]
    assert block["delta"]["n"] == 2
    assert block["n_seeds_with_ci"] == 2
    assert all(row["ci_vs_a01"] is not None for row in paired["per_seed"])

    single = run_experiment(
        ExperimentRegistry().get("A03"),
        out_dir=tmp_path, synthetic=True, sample=12, n_boot=20,
    )
    assert single["rolling_origin"] == "FINAL"
    assert single["seed"] == 42
    assert (tmp_path / "BP-A-REC-003" / "metrics.json").exists()


def test_blind_test_preflight_and_as_of_guard(tmp_path: Path) -> None:
    corpus = tmp_path / "games_with_nov.parquet"
    corpus.write_bytes(b"preflight-only stub")
    cfg = ExperimentRegistry().get("A01")
    cfg.update(
        {
            "rolling_origin": NOV_BLIND.name,
            "blind_test": True,
            "eval_games_path": str(corpus),
            "as_of_date": "2026-11-30",
        }
    )
    bad = dict(cfg)
    result = preflight(bad, synthetic=True, blind_test=True, origin=NOV_BLIND.name)
    assert not result.ok
    assert any("synthetic" in error for error in result.errors)

    good = preflight(dict(cfg), synthetic=False, blind_test=True, origin=NOV_BLIND.name)
    assert good.ok, good.errors
    assert good.checks["eval_games_path"] == str(corpus)
    assert good.checks["rolling_origin"] == NOV_BLIND.name
    assert good.checks["blind_test"] is True

    rejected = preflight(dict(cfg, rolling_origin="R9"), synthetic=True)
    assert not rejected.ok
    assert any("rolling_origin" in error for error in rejected.errors)

    frame = pd.DataFrame({"date": ["2026-11-12 19:00:00"]})
    with pytest.raises(ValueError, match="blind test"):
        _blind_as_of_check(
            as_of_date="2026-10-31",
            windows=NOV_BLIND.split_windows,
            eval_games=frame,
            synthetic=False,
        )
    _blind_as_of_check(
        as_of_date="2026-11-30",
        windows=NOV_BLIND.split_windows,
        eval_games=frame,
        synthetic=False,
    )


def test_blind_as_of_records_dual_corpus_provenance(tmp_path: Path) -> None:
    """A synthetic blind run records the eval path but never claims a corpus."""
    corpus = tmp_path / "games_with_nov.parquet"
    corpus.write_bytes(b"stub")
    bundle = build_benchmark(
        synthetic=True,
        n_decisions=8,
        seed=3,
        split_windows=dict(NOV_BLIND.split_windows),
        as_of_date="2026-11-30",
        eval_games_path=str(corpus),
        rolling_origin=NOV_BLIND.name,
        blind_test=True,
    )
    assert bundle.rolling_origin == NOV_BLIND.name
    assert bundle.eval_games_path == str(corpus)
    assert any("eval_games_path ignored" in w for w in bundle.warnings)
    assert all(
        str(t.as_of_date)[:10].startswith("2026-11") for t in bundle.test
    )


def test_leakage_audit_passes_under_custom_windows() -> None:
    windows = ROLLING_ORIGINS["R3"].split_windows
    bundle = build_benchmark(
        synthetic=True, n_decisions=18, seed=9,
        split_windows=dict(windows), rolling_origin="R3",
    )
    with split_windows_scope(windows):
        audit = audit_leakage(bundle.train + bundle.val + bundle.test)
    assert audit["verdict"] == "pass"
    assert audit["snapshot_lag_violations"] == 0
    assert audit["split_date_overlaps"] == 0
    assert set(audit["split_ranges"]) == {"train", "val", "test"}
    assert DEFAULT_SPLIT_WINDOWS["val"] == ("2026-09-01", "2026-10-01")
