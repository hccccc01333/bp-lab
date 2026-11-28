"""P0 regression tests for execution provenance and held-out A01 baselines."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import types
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from research.core.interfaces import Prediction
from research.experiments import runner


def _fake_task(decision_id: str) -> types.SimpleNamespace:
    ids = (105, 106, 107)
    return types.SimpleNamespace(
        decision_id=decision_id,
        legal_mask=np.ones(3, dtype=bool),
        hero_ids=ids,
    )


def _prediction(task: types.SimpleNamespace, score: float = 1.0) -> Prediction:
    return Prediction(
        candidate_ids=task.hero_ids,
        scores=(score, score, score),
        ranking=(1, 2, 3),
        latency_ms=0.25,
        candidate_policy="full_legal_pool",
        score_kind="prob",
    )


def _write_archive(path: Path, tasks: list[types.SimpleNamespace], **overrides: Any) -> None:
    rows = []
    for i, task in enumerate(tasks):
        row = {
            "decision_id": task.decision_id,
            "candidate_ids": list(task.hero_ids),
            "scores": [1.0, 1.0, 1.0],
            "ranking": [1, 2, 3],
            "latency_ms": 0.25,
            "candidate_policy": "full_legal_pool",
            "score_kind": "prob",
        }
        row.update(overrides)
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def _cfg(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    cfg = {
        "experiment_id": "BP-A-REC-002",
        "experiment_key": "A02",
        "task": "coach_prediction",
        "algorithm": "lightgbm",
        "dataset_version": "bp_dataset_v1",
        "split_version": "forward_v1",
        "ruleset": "kpl_global_bp",
        "validity": "rework_tier_b",
        "candidate_policy": "full_legal_pool",
        "seed": 42,
        "primary_metric": "top3",
        "baseline": "A01",
        "max_train_tasks": 20,
        "hyperparams": {},
        "meta_rate_mode": "full_corpus",
    }
    cfg.update(overrides)
    return cfg


def test_git_provenance_records_dirty_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "provenance test"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "test@example.invalid"], check=True)
    source = tmp_path / "research" / "tracked.py"
    source.parent.mkdir()
    source.write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "research" / "configs.yaml").write_text("setting: tracked\n", encoding="utf-8")
    (tmp_path / "research" / "settings.yml").write_text("setting: tracked\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'tracked'\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(tmp_path), "add", "research", "pyproject.toml"], check=True
    )
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "initial"], check=True)

    clean = runner._git_provenance(tmp_path)
    assert len(clean["commit"]) == 40
    assert runner._git_commit(tmp_path) == clean["commit"]
    assert clean["dirty_worktree"] is False
    assert clean["status_porcelain"] == []
    assert clean["source_hash"]
    expected_clean = {
        "research/tracked.py": hashlib.sha256(source.read_bytes()).hexdigest(),
        "research/configs.yaml": hashlib.sha256(
            (tmp_path / "research" / "configs.yaml").read_bytes()
        ).hexdigest(),
        "research/settings.yml": hashlib.sha256(
            (tmp_path / "research" / "settings.yml").read_bytes()
        ).hexdigest(),
        "pyproject.toml": hashlib.sha256((tmp_path / "pyproject.toml").read_bytes()).hexdigest(),
    }
    assert clean["source_file_hashes"] == expected_clean
    assert clean["source_manifest_version"] == 2
    assert clean["source_paths"] == ["research", "src/kplbp", "scripts", "dapan_bp/scripts"]
    assert clean["source_suffixes"] == [".py", ".yaml", ".yml"]
    assert clean["root_config_files"] == ["pyproject.toml"]
    assert clean["python"]["version"] == platform.python_version()
    assert clean["python"]["implementation"] == platform.python_implementation()
    assert clean["python"]["executable"] == sys.executable
    assert clean["platform"]["system"] == platform.system()
    assert clean["platform"]["release"] == platform.release()
    assert clean["platform"]["machine"] == platform.machine()
    assert set(clean["package_versions"]) == {
        "numpy", "pandas", "pyarrow", "torch", "lightgbm", "scipy", "scikit-learn"
    }
    for package, version in clean["package_versions"].items():
        try:
            expected = metadata.version(package)
        except metadata.PackageNotFoundError:
            expected = None
        assert version == expected

    source.write_text("VALUE = 2\n", encoding="utf-8")
    (tmp_path / "research" / "untracked.py").write_text("EXTRA = True\n", encoding="utf-8")
    (tmp_path / "scripts" / "launch.py").parent.mkdir()
    (tmp_path / "scripts" / "launch.py").write_text("print('run')\n", encoding="utf-8")
    (tmp_path / "scripts" / "launch.yaml").write_text("mode: run\n", encoding="utf-8")
    (tmp_path / "dapan_bp" / "scripts" / "nested.py").parent.mkdir(parents=True)
    (tmp_path / "dapan_bp" / "scripts" / "nested.py").write_text("NESTED = 1\n", encoding="utf-8")
    (tmp_path / "dapan_bp" / "scripts" / "nested.yml").write_text("nested: true\n", encoding="utf-8")
    (tmp_path / "scripts" / "ignored.toml").write_text("ignored = true\n", encoding="utf-8")
    dirty = runner._git_provenance(tmp_path)
    assert dirty["commit"] == clean["commit"]
    assert dirty["dirty_worktree"] is True
    assert any("research/tracked.py" in line and line[:2].strip() == "M"
               for line in dirty["status_porcelain"])
    assert any("?? research/untracked.py" in line for line in dirty["status_porcelain"])
    assert dirty["source_hash"] != clean["source_hash"]
    expected_dirty = {
        **expected_clean,
        "research/tracked.py": hashlib.sha256(source.read_bytes()).hexdigest(),
        "research/untracked.py": hashlib.sha256(
            (tmp_path / "research" / "untracked.py").read_bytes()
        ).hexdigest(),
        "scripts/launch.py": hashlib.sha256(
            (tmp_path / "scripts" / "launch.py").read_bytes()
        ).hexdigest(),
        "scripts/launch.yaml": hashlib.sha256(
            (tmp_path / "scripts" / "launch.yaml").read_bytes()
        ).hexdigest(),
        "dapan_bp/scripts/nested.py": hashlib.sha256(
            (tmp_path / "dapan_bp" / "scripts" / "nested.py").read_bytes()
        ).hexdigest(),
        "dapan_bp/scripts/nested.yml": hashlib.sha256(
            (tmp_path / "dapan_bp" / "scripts" / "nested.yml").read_bytes()
        ).hexdigest(),
    }
    assert dirty["source_file_hashes"] == expected_dirty
    assert "scripts/ignored.toml" not in dirty["source_file_hashes"]
    assert dirty["source_file_hashes"]["research/tracked.py"] == hashlib.sha256(
        source.read_bytes()
    ).hexdigest()


def test_package_versions_record_missing_distribution_as_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_version = runner.metadata.version

    def version(package: str) -> str:
        if package == "pyarrow":
            raise runner.metadata.PackageNotFoundError(package)
        return real_version(package)

    monkeypatch.setattr(runner.metadata, "version", version)
    versions = runner._package_versions()
    assert versions["pyarrow"] is None
    assert set(versions) == {
        "numpy", "pandas", "pyarrow", "torch", "lightgbm", "scipy", "scikit-learn"
    }
    assert versions["numpy"] == real_version("numpy")


def test_run_experiment_archives_git_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "repo"
    source = root / "research" / "runner.py"
    source.parent.mkdir(parents=True)
    source.write_text("# dirty source\n", encoding="utf-8")
    script = root / "scripts" / "launch.py"
    script.parent.mkdir()
    script.write_text("print('run')\n", encoding="utf-8")
    config = root / "research" / "config.yaml"
    config.write_text("mode: test\n", encoding="utf-8")
    root_config = root / "pyproject.toml"
    root_config.write_text("[project]\nname = 'test'\n", encoding="utf-8")

    def build(**kwargs: Any) -> Any:
        return types.SimpleNamespace(
            train=[_fake_task("train")],
            val=[],
            test=[_fake_task("test")],
            warnings=[],
            data_cutoff="2026-10-31",
            validity="synthetic",
            games_path="synthetic://none",
            n_games_dropped=0,
            meta_rate_mode="synthetic",
            version_audit={},
            rolling_origin="FINAL",
            eval_games_path="",
            corpus_provenance={"train_val": "synthetic://none"},
            split_windows={},
            validity_audit={"verdict": "pass"},
            split="test",
        )

    def evaluate_policy(**kwargs: Any) -> dict[str, Any]:
        return {"top3": 0.0, "warnings": []}

    def paired_compare(**kwargs: Any) -> dict[str, Any]:
        return {
            "delta": 0.0,
            "ci": [-0.1, 0.1],
            "n_clusters": 1,
            "ci_excludes_zero": False,
            "warnings": [],
        }

    benchmarks = types.SimpleNamespace(build_benchmark=build)
    evaluation = types.SimpleNamespace(
        evaluate_policy=evaluate_policy,
        paired_compare=paired_compare,
        calibration_report=lambda **kwargs: {},
        audit_leakage=lambda **kwargs: {"verdict": "pass"},
    )
    class StubPolicy:
        name = "test_policy"
        family = "test"

        def fit(self, train: Any, val: Any) -> None:
            return None

        def predict(self, task: Any) -> Prediction:
            return _prediction(task)

    methods = types.SimpleNamespace(METHODS={"A02": StubPolicy})
    git_provenance = runner._git_provenance
    monkeypatch.setattr(runner, "_git_provenance", lambda: git_provenance(root))
    monkeypatch.setattr(runner, "_git_commit", lambda: git_provenance(root)["commit"])
    monkeypatch.setitem(sys.modules, "research.benchmarks", benchmarks)
    monkeypatch.setitem(sys.modules, "research.evaluation", evaluation)
    monkeypatch.setitem(sys.modules, "research.methods", methods)

    cfg = _cfg(tmp_path, max_train_tasks=1)
    _write_archive(tmp_path / "out" / "BP-A-REC-001" / "predictions.parquet", [_fake_task("test")])
    record = runner.run_experiment(
        cfg, out_dir=tmp_path / "out", synthetic=True, sample=1, n_boot=5
    )
    assert record["status"] == "ok", record["failure_reason"]
    metadata = json.loads(
        (tmp_path / "out" / cfg["experiment_id"] / "model_metadata.json").read_text("utf-8")
    )
    provenance = metadata["git_provenance"]
    assert provenance["commit"] == ""
    assert provenance["dirty_worktree"] is None
    assert provenance["source_hash"] == runner._source_hash(root)[0]
    assert provenance["source_file_hashes"] == {
        relative: hashlib.sha256(path.read_bytes()).hexdigest()
        for relative, path in (
            ("research/runner.py", source),
            ("research/config.yaml", config),
            ("scripts/launch.py", script),
            ("pyproject.toml", root_config),
        )
    }
    assert provenance["python"] == {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
    }
    assert provenance["platform"] == {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
    }
    assert set(provenance["package_versions"]) == set(runner._PROVENANCE_DEPENDENCIES)
    assert metadata["git_commit"] == ""
    assert "source hash" in (tmp_path / "out" / cfg["experiment_id"] / "comparison.md").read_text(
        "utf-8"
    )


def test_asof_full_records_observable_and_eval_meta_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from research.benchmarks.coach_prediction import benchmark as benchmark_module

    games = tmp_path / "games.parquet"
    eval_games = tmp_path / "games_with_nov.parquet"
    games.write_bytes(b"observable corpus bytes")
    eval_games.write_bytes(b"evaluation corpus bytes")
    monkeypatch.setattr(benchmark_module, "OBSERVABLE_GAMES", games)

    helper = benchmark_module._record_asof_meta_provenance
    provenance: dict[str, str] = {"train_val": "task corpus"}
    audit: dict[str, Any] = {"meta_rate_mode": "asof_full"}
    helper(
        provenance,
        audit,
        meta_rate_mode="asof_full",
        observable_path=games,
        eval_path=eval_games,
    )
    assert provenance["meta_asof_full"] == (
        f"{games} (sha256:{hashlib.sha256(games.read_bytes()).hexdigest()[:16]})"
    )
    assert audit["meta_rate_source"] == provenance["meta_asof_full"]
    assert audit["eval_meta_rate_source"] == provenance["eval_meta"]

    lagged_provenance: dict[str, str] = {}
    lagged_audit: dict[str, Any] = {}
    helper(
        lagged_provenance,
        lagged_audit,
        meta_rate_mode="lagged",
        observable_path=games,
        eval_path=eval_games,
    )
    assert "meta_asof_full" not in lagged_provenance
    assert "meta_rate_source" not in lagged_audit
    assert lagged_provenance["eval_meta"] == provenance["eval_meta"]


def test_real_asof_bundle_calls_meta_provenance_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from research.benchmarks.coach_prediction import benchmark as benchmark_module

    games = tmp_path / "games.parquet"
    observable = tmp_path / "observable.parquet"
    eval_games = tmp_path / "games_with_nov.parquet"
    for path in (games, observable, eval_games):
        path.write_bytes(path.name.encode("ascii"))
    monkeypatch.setattr(benchmark_module, "OBSERVABLE_GAMES", observable)

    empty = pd.DataFrame({"date": []})
    task = types.SimpleNamespace(
        as_of_date="2026-10-31", meta={}, state=types.SimpleNamespace()
    )

    class FakeTaskBuilder:
        def __init__(self, **kwargs: Any) -> None:
            self.hero_ids = (105, 106, 107)
            self.table = object()
            self.data_cutoff = "2026-10-31"

        def build(self, spec: Any) -> Any:
            return types.SimpleNamespace(tasks=[task], warnings=[])

    class FakeRates:
        @classmethod
        def from_observable_games(cls, hero_ids: Any) -> FakeRates:
            return cls()

        @classmethod
        def from_games(cls, frame: Any, hero_ids: Any) -> FakeRates:
            return cls()

        def table_for(self, as_of: str, table: Any) -> tuple[Any, str]:
            return table, "2026-10-29"

    monkeypatch.setattr(benchmark_module.pd, "read_parquet", lambda *a, **k: empty)
    monkeypatch.setattr(benchmark_module, "TaskBuilder", FakeTaskBuilder)
    monkeypatch.setattr(benchmark_module, "LaggedMetaRates", FakeRates)
    monkeypatch.setattr(benchmark_module, "audit_validity", lambda *a, **k: {"verdict": "pass"})
    monkeypatch.setattr(benchmark_module, "audit_version_drift", lambda tasks: {})

    bundle = benchmark_module._build_real_bundle(
        games_path=str(games),
        validity="unfiltered",
        meta_rate_mode="asof_full",
        split="test",
        as_of_date="2026-10-31",
        sample_limit=None,
        seed=42,
        dataset_version="bp_dataset_v1",
        split_version="forward_v1",
        warnings=[],
        split_windows={
            "train": (None, "2026-09-01"),
            "val": ("2026-09-01", "2026-10-01"),
            "test": ("2026-10-01", "2026-11-01"),
            "forward": ("2026-11-01", None),
        },
        eval_games_path=str(eval_games),
        rolling_origin="NOV_BLIND",
        blind_test=False,
    )
    assert bundle.corpus_provenance["meta_asof_full"] == (
        f"{observable} (sha256:{hashlib.sha256(observable.read_bytes()).hexdigest()[:16]})"
    )
    assert bundle.corpus_provenance["eval_meta"] == (
        f"{eval_games} (sha256:{hashlib.sha256(eval_games.read_bytes()).hexdigest()[:16]})"
    )
    assert bundle.validity_audit["meta_rate_source"] == bundle.corpus_provenance["meta_asof_full"]
    assert bundle.validity_audit["eval_meta_rate_source"] == bundle.corpus_provenance["eval_meta"]


@pytest.mark.parametrize("declared", [False, True])
def test_missing_a01_archive_fails_without_fit_or_uniform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declared: bool
) -> None:
    tasks = [_fake_task("test-1")]
    fit_calls: list[Any] = []
    uniform_calls: list[Any] = []

    class FreshFit:
        def fit(self, tasks: Any) -> None:
            fit_calls.append(tasks)

        def predict(self, task: Any) -> Prediction:
            return _prediction(task)

    monkeypatch.setitem(runner.lazy_import("research.methods").METHODS, "A01", FreshFit)
    monkeypatch.setattr(runner, "_uniform_predictions", lambda *a, **k: uniform_calls.append(a))
    cfg = _cfg(tmp_path)
    if declared:
        cfg["a01_predictions_path"] = str(tmp_path / "missing.parquet")

    with pytest.raises(runner._RunnerStop) as caught:
        runner._baseline_predictions(cfg, tasks, tmp_path, warnings=[])
    assert caught.value.status == "unavailable"
    assert caught.value.verdict == "pending_reproduction"
    assert "does not exist" in caught.value.reason
    assert "No fresh-fit or uniform substitution" in caught.value.reason
    assert fit_calls == []
    assert uniform_calls == []


@pytest.mark.parametrize("failure", ["corrupt", "missing_decision", "duplicate", "restricted_pool"])
def test_unusable_a01_archive_never_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    tasks = [_fake_task("test-1"), _fake_task("test-2")]
    archive = tmp_path / "a01.parquet"
    if failure == "corrupt":
        archive.write_bytes(b"not a parquet file")
    elif failure == "missing_decision":
        _write_archive(archive, tasks[:1])
    elif failure == "duplicate":
        _write_archive(archive, tasks + tasks[:1])
    else:
        _write_archive(archive, tasks, candidate_policy="top3_prior")

    def must_not_fit(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("an unusable A01 archive must not be replaced by fresh fit")

    monkeypatch.setattr(runner, "_instantiate", must_not_fit)
    monkeypatch.setattr(runner, "_uniform_predictions", must_not_fit)
    with pytest.raises(runner._RunnerStop) as caught:
        runner._baseline_predictions(
            _cfg(tmp_path, a01_predictions_path=str(archive)), tasks, tmp_path, warnings=[]
        )
    assert caught.value.status == "unavailable"
    assert caught.value.verdict == "pending_reproduction"
    assert "archive is unusable" in caught.value.reason


def test_valid_archived_a01_path_still_works(tmp_path: Path) -> None:
    tasks = [_fake_task("test-2"), _fake_task("test-1")]
    archive = tmp_path / "BP-A-REC-001" / "predictions.parquet"
    _write_archive(archive, list(reversed(tasks)))
    predictions, source = runner._baseline_predictions(_cfg(tmp_path), tasks, tmp_path, warnings=[])
    assert [p.scores for p in predictions] == [(1.0, 1.0, 1.0), (1.0, 1.0, 1.0)]
    assert "archived A01 predictions" in source
    assert str(archive) in source

    explicit = tmp_path / "explicit.parquet"
    _write_archive(explicit, tasks)
    predictions, source = runner._baseline_predictions(
        _cfg(tmp_path, a01_predictions_path=str(explicit)), tasks, tmp_path, warnings=[]
    )
    assert len(predictions) == len(tasks)
    assert str(explicit) in source


def test_missing_archive_runner_record_is_not_comparable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tasks = [_fake_task("test-1")]
    bundle = types.SimpleNamespace(
        train=[_fake_task("train")],
        val=[],
        test=tasks,
        warnings=[],
        data_cutoff="2026-10-31",
        validity="synthetic",
        games_path="synthetic://none",
        n_games_dropped=0,
        meta_rate_mode="synthetic",
        version_audit={},
        rolling_origin="FINAL",
        eval_games_path="",
        corpus_provenance={"train_val": "synthetic://none"},
        split_windows={},
        validity_audit={"verdict": "pass"},
        split="test",
    )

    class Policy:
        name = "test_policy"
        family = "test"

        def fit(self, train: Any, val: Any) -> None:
            return None

        def predict(self, task: Any) -> Prediction:
            return _prediction(task)

    evaluation = types.SimpleNamespace(
        evaluate_policy=lambda **kwargs: {"top3": 0.0, "warnings": []},
        paired_compare=lambda **kwargs: pytest.fail("paired_compare must not run without A01"),
        calibration_report=lambda **kwargs: pytest.fail("comparison already failed"),
        audit_leakage=lambda **kwargs: {"verdict": "pass"},
    )
    monkeypatch.setattr(
        runner,
        "_build_bundle",
        lambda *a, **k: bundle,
    )
    monkeypatch.setattr(runner, "_load_policy", lambda *a, **k: Policy())
    monkeypatch.setitem(sys.modules, "research.evaluation", evaluation)
    cfg = _cfg(tmp_path)
    record = runner.run_experiment(cfg, out_dir=tmp_path, synthetic=True, sample=1, n_boot=5)
    assert record["status"] == "unavailable"
    assert record["verdict"] == "pending_reproduction"
    assert record["comparison"] == {}
    assert "No fresh-fit or uniform substitution" in record["failure_reason"]
