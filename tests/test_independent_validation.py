"""Contract tests for the data-free P2 independent-validation dry-run."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from research.experiments.independent_validation import (
    A05_SEEDS,
    DEFAULT_BOOTSTRAP,
    ENTRYPOINT,
    INFORMATION_CLASSES,
    LEVEL_K_LABELS,
    PROTOCOL_ID,
    build_default_manifest,
    dry_run,
    validate_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


def _ready_manifest() -> dict:
    manifest = build_default_manifest()
    manifest["dapan"]["capture_id"] = "capture-p2-001"
    manifest["dapan"]["selection_audit_sha256"] = hashlib.sha256(
        b"capture-selection-audit"
    ).hexdigest()
    for index, window in enumerate(manifest["a05"]["windows"], start=1):
        window["version"] = f"patch-{index}"
        window["train_teams"] = ["train-a", "train-b"]
        window["evaluation_teams"] = [f"eval-{index}"]
        window["model_manifest"] = {
            "code_commit": f"commit-{index}",
            "a05_sha256": hashlib.sha256(f"a05-{index}".encode()).hexdigest(),
            "a01_sha256": hashlib.sha256(f"a01-{index}".encode()).hexdigest(),
        }
    manifest["expert_stack"]["manifest"] = {
        "code_commit": "stack-commit-sha",
        "answer_key_sha256": hashlib.sha256(b"answer-key").hexdigest(),
        "test_manifest_sha256": hashlib.sha256(b"test-manifest").hexdigest(),
    }
    manifest["expert_stack"]["attestation_sha256"] = hashlib.sha256(
        b"expert-annotations-and-pairwise"
    ).hexdigest()
    return manifest


def _sidecar(window: dict, *, series_count: int = 30, decision_count: int = 200) -> dict:
    return {
        "protocol_id": PROTOCOL_ID,
        "window_id": window["id"],
        "captured_at": window["end"] + "T00:00:00+08:00",
        "training_cutoff": window["training_cutoff"],
        "window_start": window["start"] + "T00:00:00+08:00",
        "window_end": window["end"] + "T00:00:00+08:00",
        "game_order_source": "explicit_event_log",
        "game_cluster_column": "game_cluster_id",
        "account_cluster_column": "account_cluster_id",
        "team_label_blue": "team_label_blue",
        "team_label_red": "team_label_red",
        "series_ids": [f"{window['id']}-series-{index:03d}" for index in range(series_count)],
        "series_count": series_count,
        "decision_count": decision_count,
        "game_count": decision_count // 20,
        "cluster_disjointness": {
            "series_ids_vs_other_windows": "declared_disjoint",
            "game_cluster_ids_vs_other_windows": "declared_disjoint",
        },
        "train_teams": window["train_teams"],
        "evaluation_teams": window["evaluation_teams"],
    }


def _materialize_sidecars(manifest: dict, root: Path) -> None:
    for window in manifest["a05"]["windows"]:
        path = root / f"{window['id']}.json"
        path.write_text(json.dumps(_sidecar(window)), encoding="utf-8")
        window["data_manifest"]["path"] = path.name
        window["data_manifest"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    dapan_path = root / "dapan.json"
    dapan_sidecar = _sidecar(manifest["a05"]["windows"][0])
    dapan_sidecar.update(
        {
            "window_id": "dapan-new-capture",
            "captured_at": "2026-12-03T00:00:00+08:00",
            "series_count": 30,
            "series_ids": [f"dapan-series-{index:03d}" for index in range(30)],
            "decision_count": 200,
        }
    )
    dapan_path.write_text(json.dumps(dapan_sidecar), encoding="utf-8")
    manifest["dapan"]["data_manifest"] = {
        "path": dapan_path.name,
        "sha256": hashlib.sha256(dapan_path.read_bytes()).hexdigest(),
        "captured_at": dapan_sidecar["captured_at"],
    }


def test_default_protocol_is_valid_but_real_inputs_are_blocked() -> None:
    result = validate_manifest(build_default_manifest())
    assert result.protocol_ok is True
    assert result.input_readiness is False
    assert result.status == "PROTOCOL_VALID_INPUTS_BLOCKED"
    assert result.exit_code == 3
    assert result.errors == ()
    assert result.blocking_inputs
    assert all(
        any(word in item for word in ("missing", "provide", "not declared"))
        for item in result.blocking_inputs
    )
    assert result.checks["rules"]["no_external_calls"] is True
    assert result.checks["rules"]["no_training"] is True
    assert result.checks["rules"]["no_data_generation"] is True
    assert result.checks["rules"]["no_video_generation"] is True
    assert result.checks["rules"]["no_commit_or_push"] is True
    assert len(result.checks["a05"]["windows"]) == 3
    assert result.checks["a05"]["seeds"] == list(A05_SEEDS)
    assert result.checks["a05"]["bootstrap"]["resamples"] == DEFAULT_BOOTSTRAP
    assert result.checks["a05"]["hierarchical_cluster_bootstrap"] is True
    assert result.checks["dapan"]["hierarchical_cluster_bootstrap"] is True
    assert tuple(result.checks["expert_stack"]["information_classes"]) == INFORMATION_CLASSES
    assert tuple(result.checks["expert_stack"]["level_k_labels"]) == LEVEL_K_LABELS


def test_default_manifest_is_not_mutated_by_validation() -> None:
    manifest = build_default_manifest()
    before = copy.deepcopy(manifest)
    validate_manifest(manifest)
    assert manifest == before


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda m: m["a05"].update(candidate_policy="top15_union"), "full_legal_pool"),
        (lambda m: m["a05"].update(seeds=[42, 43]), "a05.seeds"),
        (lambda m: m["a05"]["bootstrap"].update(cluster="decision"), "a05.bootstrap.cluster"),
        (lambda m: m["a05"]["bootstrap"].update(resamples=100), "a05.bootstrap.resamples"),
        (lambda m: m["a05"]["multiplicity"].update(method="bonferroni"), "holm"),
        (lambda m: m["a05"].update(sesoi_top3=0.01), "a05.sesoi_top3"),
        (lambda m: m["a05"]["windows"].pop(), "at least three"),
        (lambda m: m["a05"]["windows"][1].update(start="2026-12-15"), "must be 2027-01-01"),
        (lambda m: m["a05"]["windows"][0].update(training_cutoff="2026-12-02T00:00:00+08:00"), "precede"),
        (lambda m: m["a05"]["windows"][0].update(train_teams=["team-a"], evaluation_teams=["team-a"]), "leakage"),
        (lambda m: m["a05"]["windows"][1].update(evaluation_teams=["eval-1"] * 5), "duplicates"),
        (lambda m: m["dapan"].update(real_team_labels=False), "real_team_labels"),
        (lambda m: m["dapan"].update(cluster_columns=["game_id"]), "cluster_columns"),
        (lambda m: m["dapan"]["pre_bp_rating"].update(field="masterScore"), "post-game"),
        (lambda m: m["dapan"]["forbidden_post_game_fields"].remove("masterScore"), "forbidden_post_game_fields"),
        (lambda m: m["dapan"]["estimands"].pop("counter"), "exactly style, counter and win"),
        (lambda m: m["dapan"]["estimands"]["win"].update(sesoi=0.01), "win.sesoi"),
        (lambda m: m["expert_stack"]["information_classes"].pop(), "information_classes"),
        (lambda m: m["expert_stack"]["level_k_labels"].pop(), "level_k_labels"),
        (lambda m: m["expert_stack"].update(annotators_min=2), "annotators_min"),
        (lambda m: m["expert_stack"]["pairwise"].update(blind=False), "pairwise.blind"),
        (lambda m: m["expert_stack"]["ablations"].pop(), "ablations"),
        (lambda m: m["expert_stack"]["mechanism_gates"]["mcts"].update(alternating_zero_sum=False), "alternating_zero_sum"),
        (lambda m: m["expert_stack"]["mechanism_gates"]["series_dp"].update(calibrated_p_required_for_quality_claim=False), "calibrated_p_required"),
    ],
)
def test_invalid_protocol_declarations_fail_closed(mutate, message: str) -> None:
    manifest = build_default_manifest()
    mutate(manifest)
    result = validate_manifest(manifest, require_inputs=False)
    assert result.protocol_ok is False
    assert result.exit_code == 2
    assert result.status == "INVALID"
    assert any(message in error for error in result.errors), result.errors


def test_protocol_only_does_not_check_local_files() -> None:
    result = validate_manifest(build_default_manifest(), require_inputs=False)
    assert result.protocol_ok is True
    assert result.input_readiness is False
    assert result.exit_code == 3
    assert result.checks["local_inputs"] == []
    assert any("--protocol-only" in warning for warning in result.warnings)


def test_declared_local_inputs_ready_but_external_audits_still_block(tmp_path: Path) -> None:
    manifest = _ready_manifest()
    _materialize_sidecars(manifest, tmp_path)
    result = validate_manifest(manifest, root=tmp_path)
    assert result.protocol_ok is True, result.errors
    assert result.input_readiness is False
    assert result.status == "PROTOCOL_VALID_INPUTS_BLOCKED"
    assert result.exit_code == 3
    assert len(result.checks["local_inputs"]) == 4
    assert all(item["exists"] and item["sha256_match"] for item in result.checks["local_inputs"])
    assert all(item["sidecar_valid"] for item in result.checks["local_inputs"])
    assert all(
        item["cluster_disjointness_declared"] for item in result.checks["local_inputs"]
    )
    assert any("a05:" in item and "cluster" in item for item in result.blocking_inputs)
    assert any("expert_stack:" in item and "annotators" in item for item in result.blocking_inputs)


def test_hash_mismatch_blocks_readiness(tmp_path: Path) -> None:
    manifest = _ready_manifest()
    _materialize_sidecars(manifest, tmp_path)
    first = tmp_path / "W1.json"
    first.write_text(first.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    result = validate_manifest(manifest, root=tmp_path)
    assert result.protocol_ok is False
    assert result.exit_code == 2
    assert any("SHA-256 mismatch" in error for error in result.errors)
    assert any("SHA-256 mismatch" in item for item in result.blocking_inputs)


def test_sidecar_count_and_window_mismatch_fail_closed(tmp_path: Path) -> None:
    manifest = _ready_manifest()
    _materialize_sidecars(manifest, tmp_path)
    path = tmp_path / "W1.json"
    sidecar = json.loads(path.read_text(encoding="utf-8"))
    sidecar["decision_count"] = 199
    sidecar["window_id"] = "W2"
    sidecar["cluster_disjointness"]["game_cluster_ids_vs_other_windows"] = "unknown"
    path.write_text(json.dumps(sidecar), encoding="utf-8")
    manifest["a05"]["windows"][0]["data_manifest"]["sha256"] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    result = validate_manifest(manifest, root=tmp_path)
    assert result.protocol_ok is False
    assert any("decision_count" in error for error in result.errors)
    assert any("window_id" in error for error in result.errors)
    assert any("game_cluster_ids_vs_other_windows" in error for error in result.errors)


def test_sidecar_team_leakage_fails_closed(tmp_path: Path) -> None:
    manifest = _ready_manifest()
    _materialize_sidecars(manifest, tmp_path)
    path = tmp_path / "W2.json"
    sidecar = json.loads(path.read_text(encoding="utf-8"))
    sidecar["train_teams"] = ["train-a", "eval-2"]
    path.write_text(json.dumps(sidecar), encoding="utf-8")
    manifest["a05"]["windows"][1]["data_manifest"]["sha256"] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    result = validate_manifest(manifest, root=tmp_path)
    assert result.protocol_ok is False
    assert any("overlap" in error or "leakage" in error for error in result.errors)


def test_missing_local_input_file_is_not_silently_ready(tmp_path: Path) -> None:
    manifest = _ready_manifest()
    _materialize_sidecars(manifest, tmp_path)
    (tmp_path / "W1.json").unlink()
    result = validate_manifest(manifest, root=tmp_path)
    assert result.protocol_ok is False
    assert result.input_readiness is False
    assert any("does not exist" in error for error in result.errors)


def test_yaml_manifest_relative_paths_resolve_from_manifest_directory(tmp_path: Path) -> None:
    manifest = _ready_manifest()
    _materialize_sidecars(manifest, tmp_path)
    manifest_path = tmp_path / "protocol.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest, allow_unicode=True), encoding="utf-8")
    result = dry_run(manifest_path=manifest_path)
    assert result.protocol_ok is True, result.errors
    assert result.input_readiness is False
    assert result.exit_code == 3
    assert result.checks["manifest_path"] == str(manifest_path.resolve())
    assert any("annotators" in item for item in result.blocking_inputs)


def test_cli_default_returns_three_for_blocked_inputs() -> None:
    completed = subprocess.run(
        [sys.executable, str(ENTRYPOINT), "--dry-run", "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 3, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["protocol_ok"] is True
    assert payload["input_readiness"] is False
    assert payload["status"] == "PROTOCOL_VALID_INPUTS_BLOCKED"
    assert payload["blocking_inputs"]


def test_cli_rejects_execution_without_dry_run() -> None:
    completed = subprocess.run(
        [sys.executable, str(ENTRYPOINT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 2
    assert "--dry-run" in completed.stderr


def test_cli_protocol_only_json_is_serializable() -> None:
    completed = subprocess.run(
        [sys.executable, str(ENTRYPOINT), "--dry-run", "--protocol-only", "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 3, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["protocol_ok"] is True
    assert payload["checks"]["a05"]["windows"][0]["start"] == "2026-12-01"


def test_manifest_hash_is_deterministic_and_content_sensitive() -> None:
    manifest = build_default_manifest()
    first = validate_manifest(manifest, require_inputs=False)
    second = validate_manifest(copy.deepcopy(manifest), require_inputs=False)
    assert first.manifest_sha256 == second.manifest_sha256
    changed = copy.deepcopy(manifest)
    changed["a05"]["sesoi_top3"] = 0.01
    third = validate_manifest(changed, require_inputs=False)
    assert third.manifest_sha256 != first.manifest_sha256
