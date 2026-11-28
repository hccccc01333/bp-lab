"""Fast synthetic tests for the BP Research Lab V1 lifecycle.

The parallel agents' modules (benchmarks, evaluation, methods) are used when
present.  If one has not landed yet, this file installs a minimal, clearly
labelled local stub via ``monkeypatch`` — the fallback lives here in the tests,
never in the modules owned by other agents.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from research.core.interfaces import Prediction, from_prob_vector
from research.experiments import (
    ExperimentRegistry,
    REQUIRED_KEYS,
    classify_verdict,
    compare_experiments,
    preflight,
    run_experiment,
)
from research.findings import all_findings, query_findings, seed_findings
from research.findings import store as findings_store

VALID_VERDICTS = {
    "supports_improvement",
    "no_gain",
    "insufficient_evidence",
    "invalid",
    "pending_reproduction",
}
ARCHIVE_FILES = {
    "config.yaml",
    "metrics.json",
    "predictions.parquet",
    "model_metadata.json",
    "comparison.md",
}


def _stub_tasks(n: int) -> list[Any]:
    """Minimal DecisionTask-like objects for the test-only fallback."""
    tasks = []
    for i in range(n):
        ids = tuple(1000 + h for h in range(100))
        mask = np.ones(len(ids), dtype=bool)
        mask[:5] = False
        state = types.SimpleNamespace(hero_table=types.SimpleNamespace(hero_ids=ids))
        tasks.append(
            types.SimpleNamespace(
                decision_id=f"stub-series-{i // 20}-d{i:04d}",
                series_id=f"stub-series-{i // 20}",
                league_id="stub-league",
                phase="pick" if i % 2 else "ban",
                expert_index=int(np.flatnonzero(mask)[i % 90]),
                legal_mask=mask,
                state=state,
                meta={},
            )
        )
    return tasks


class _StubPolicy:
    """Deterministic full-legal predictor; test-only fallback for A01."""

    name = "stub_frequency"
    family = "statistical"

    def __init__(self, **kwargs: Any) -> None:
        self.seed = int(kwargs.get("seed", 42))

    def fit(self, train: Any, val: Any = None) -> "_StubPolicy":
        return self

    def predict(self, task: Any) -> Prediction:
        ids = tuple(int(h) for h in task.state.hero_table.hero_ids)
        mask = np.asarray(task.legal_mask, dtype=bool)
        probs = np.zeros(len(ids), dtype=np.float64)
        legal = np.flatnonzero(mask)
        rng = np.random.default_rng(self.seed + int(task.expert_index))
        probs[legal] = rng.random(len(legal)) + 1.0
        return from_prob_vector(probs, ids, mask, latency_ms=0.1)


def _install_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install fallbacks ONLY for modules that failed to import."""
    for name in ("research.benchmarks", "research.evaluation", "research.methods"):
        try:
            importlib.import_module(name)
        except Exception:
            pass
        else:
            continue

        stub = types.ModuleType(name)
        if name == "research.benchmarks":
            stub.DATASET_VERSION = "bp_dataset_v1"
            stub.SPLIT_VERSION = "forward_v1"
            stub.RULESETS = ("kpl_global_bp", "training_room_bp", "ranked_bp")
            stub.BenchmarkBundle = dict

            def build_benchmark(**kwargs: Any) -> Any:
                n = int(kwargs.get("n_decisions") or kwargs.get("sample_limit") or 60)
                tasks = _stub_tasks(n)
                return types.SimpleNamespace(
                    train=tasks, val=tasks[: max(1, n // 4)], test=tasks,
                    hero_ids=tuple(1000 + h for h in range(100)), warnings=[],
                    data_cutoff="stub", spec=None,
                )

            stub.build_benchmark = build_benchmark
        elif name == "research.evaluation":
            def evaluate_policy(predictions: Any, tasks: Any, **kwargs: Any) -> dict[str, Any]:
                hits = sum(
                    int(t.expert_index in p.candidate_ids[:3])
                    for p, t in zip(predictions, tasks)
                )
                return {
                    "n": len(tasks),
                    "top3": hits / max(1, len(tasks)),
                    "top1": 0.0, "top5": 0.0, "nll": 1.0, "brier": 0.2, "ece": 0.05,
                    "latency_ms_mean": 0.1, "candidate_coverage": 1.0,
                    "candidate_policy": "full_legal_pool", "per_phase": {}, "per_league": {},
                    "top3_cluster_ci": {"n_clusters": 3}, "warnings": [],
                }

            def paired_compare(a: Any, b: Any, tasks: Any, **kwargs: Any) -> dict[str, Any]:
                return {
                    "delta": 0.01, "ci": [-0.01, 0.03], "n_clusters": 3,
                    "ci_excludes_zero": False, "sign_test": {"p": 0.5},
                    "coverage_a": 1.0, "coverage_b": 1.0, "warnings": [],
                }

            def calibration_report(predictions: Any, tasks: Any, **kwargs: Any) -> dict[str, Any]:
                return {"n": len(tasks), "ece": 0.05, "bins": [], "warnings": []}

            def audit_leakage(tasks: Any, **kwargs: Any) -> dict[str, Any]:
                return {"n": len(tasks), "verdict": "pass", "violations": []}

            stub.evaluate_policy = evaluate_policy
            stub.paired_compare = paired_compare
            stub.calibration_report = calibration_report
            stub.audit_leakage = audit_leakage
        else:
            stub.METHODS = {f"A0{i}": _StubPolicy for i in range(1, 7)}
        monkeypatch.setitem(sys.modules, name, stub)


@pytest.fixture(autouse=True)
def _parallel_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_stubs(monkeypatch)


@pytest.fixture
def isolated_findings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "findings.jsonl"
    monkeypatch.setattr(findings_store, "FINDINGS_PATH", path)
    return path


def test_registry_loads_six_configs() -> None:
    registry = ExperimentRegistry()
    assert len(registry) == 6
    assert registry.ids() == ["A01", "A02", "A03", "A04", "A05", "A06"]
    for cfg in registry.all():
        assert all(key in cfg for key in REQUIRED_KEYS)
        assert cfg["experiment_id"].startswith("BP-A-REC-00")
        assert cfg["dataset_version"] == "bp_dataset_v1"
        assert cfg["split_version"] == "forward_v1"
        assert cfg["ruleset"] == "kpl_global_bp"
        assert cfg["validity"] == "rework_tier_b"
        assert cfg["candidate_policy"] == "full_legal_pool"
    assert registry.get("A01") == registry.get("BP-A-REC-001")
    assert registry.get("A06")["algorithm"] == "v29np"


def test_preflight_catches_bad_config() -> None:
    cfg = ExperimentRegistry().get("A01")
    good = preflight(cfg, synthetic=True)
    assert good.ok, good.errors

    bad = dict(cfg)
    bad.update(
        {
            "dataset_version": "not_a_dataset",
            "ruleset": "ranked_bp",
            "seed": float("nan"),
            "validity": "not_a_validity_policy",
            "candidate_policy": "unknown_pool",
        }
    )
    result = preflight(bad, synthetic=True)
    assert not result.ok
    text = " ".join(result.errors)
    assert "dataset_version" in text
    assert "ruleset" in text
    assert "seed" in text
    assert "validity" in text
    assert "candidate_policy" in text
    assert result["ok"] is False


def test_run_experiment_writes_all_files(tmp_path: Path) -> None:
    cfg = ExperimentRegistry().get("A01")
    record = run_experiment(
        cfg, out_dir=tmp_path, synthetic=True, sample=60, n_boot=100
    )
    record_dir = tmp_path / str(cfg["experiment_id"])
    assert {p.name for p in record_dir.iterdir()} == ARCHIVE_FILES

    import json

    import pandas as pd
    import yaml

    metrics = json.loads((record_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["experiment_id"] == "BP-A-REC-001"
    assert metrics["seed"] == 42
    assert metrics["verdict"] in VALID_VERDICTS
    assert metrics["status"] in {"ok", "invalid", "unavailable"}
    assert "runtime_seconds" in metrics and "created_at" in metrics
    assert "comparison" in metrics and "calibration" in metrics and "leakage_audit" in metrics
    assert "top3" in metrics and "candidate_coverage" in metrics
    # Synthetic bundles honestly record validity="synthetic"; real runs use the
    # config's rework_tier_b cleaned corpus.
    assert metrics["validity"] in {"rework_tier_b", "synthetic"}
    assert "games_path" in metrics and "validity_audit" in metrics
    assert "n_games_dropped" in metrics
    assert metrics["caveat"] or not metrics["validity_audit"].get("meta_rate_asof_leak")
    assert record["verdict"] == metrics["verdict"]
    if record["status"] == "ok":
        sensitivity = metrics["data_validity_sensitivity"]
        assert sensitivity["sensitivity_validity"] == "unfiltered"
        assert sensitivity["cleaned_top3"] == metrics["top3"]
        assert "interpretation" in sensitivity and "n_games_unfiltered" in sensitivity

    resolved = yaml.safe_load((record_dir / "config.yaml").read_text(encoding="utf-8"))
    assert resolved["experiment_id"] == cfg["experiment_id"]
    assert resolved["validity"] == "rework_tier_b"  # config always declares cleaned data
    frame = pd.read_parquet(record_dir / "predictions.parquet")
    assert len(frame) == 60
    assert {"candidate_ids", "scores", "latency_ms"} <= set(frame.columns)
    model_meta = json.loads((record_dir / "model_metadata.json").read_text(encoding="utf-8"))
    assert model_meta["validity"] == metrics["validity"]
    assert "validity_audit" in model_meta and "n_games_dropped" in model_meta
    comparison_md = (record_dir / "comparison.md").read_text(encoding="utf-8")
    assert "DATA vs RESULTS" in comparison_md


def test_findings_seed_idempotent_and_query(isolated_findings: Path) -> None:
    assert seed_findings() == 6
    assert seed_findings() == 0
    assert len(all_findings()) == 6
    assert isolated_findings.exists()

    hits = query_findings("capability")
    assert any(f["id"] == "FND-CAPABILITY-001" for f in hits)
    assert query_findings("hero rework")
    assert any(f["id"] == "FND-REWORK-VALIDITY-001" for f in all_findings())
    assert all(f["reopen_conditions"] for f in all_findings())
    assert query_findings("capability", tags=["ope"]) == []
    assert len(query_findings("ess", tags=["value"])) == 1


def test_compare_produces_honest_leaderboard(tmp_path: Path) -> None:
    import json

    a01_dir = tmp_path / "BP-A-REC-001"
    a01_dir.mkdir()
    fake = {
        "experiment_id": "BP-A-REC-001", "algorithm": "frequency", "status": "ok",
        "verdict": "no_gain", "top3": 0.4, "candidate_coverage": 0.95,
        "dataset_version": "bp_dataset_v1", "split_version": "forward_v1",
        "ruleset": "kpl_global_bp", "candidate_policy": "full_legal_pool",
        "synthetic": True, "comparison": {"delta": 0.01, "ci": [-0.02, 0.04], "n_clusters": 9},
    }
    (a01_dir / "metrics.json").write_text(
        json.dumps(fake, ensure_ascii=False), encoding="utf-8"
    )

    result = compare_experiments(["A01", "A06"], out_dir=tmp_path)
    comparison = Path(result["paths"]["comparison.md"]).read_text(encoding="utf-8")
    leaderboard = Path(result["paths"]["leaderboard.md"]).read_text(encoding="utf-8")
    assert "DATA vs RESULTS" in comparison and "DATA vs RESULTS" in leaderboard
    assert "unavailable" in leaderboard
    assert "—" in leaderboard
    assert len(result["rows"]) == 2
    assert result["rows"][1]["top3"] == "—"

    assert classify_verdict(
        "ok", {"delta": 0.02, "ci": [0.01, 0.03], "n_clusters": 12}, {"verdict": "pass"}
    ) == "supports_improvement"
    assert classify_verdict(
        "ok", {"delta": 0.0, "ci": [-0.01, 0.01], "n_clusters": 12}, {"verdict": "pass"}
    ) == "no_gain"
    assert classify_verdict(
        "ok", {"delta": 0.02, "ci": [0.01, 0.03], "n_clusters": 3}, {"verdict": "pass"}
    ) == "insufficient_evidence"
    assert classify_verdict("unavailable", {}, {}) == "pending_reproduction"
    assert classify_verdict("invalid", {}, {}) == "invalid"
