"""Regression tests for golden-hash freeze and submission gating.

Instrument tests only: they verify the protocol §7.1 gate, not any score.
"""
from __future__ import annotations

import json
from pathlib import Path

from kplbp.bench.submission import (
    REQUIRED_FIELDS,
    freeze_golden,
    sha256_file,
    validate_submission,
)


def test_sha256_is_stable(tmp_path: Path) -> None:
    p = tmp_path / "x.bin"
    p.write_bytes(b"hokdraftbench")
    assert sha256_file(p) == sha256_file(p)
    assert len(sha256_file(p)) == 64


def test_freeze_golden_uses_repo_relative_paths(tmp_path: Path) -> None:
    payload = freeze_golden(output=tmp_path / "golden.json")
    saved = json.loads((tmp_path / "golden.json").read_text(encoding="utf-8"))
    assert saved == payload
    for name, entry in payload["inputs"].items():
        assert "path" in entry and "sha256" in entry
        p = entry["path"]
        assert not Path(p).is_absolute(), f"{name}: absolute path leaked: {p}"
        assert not p.startswith(("D:", "C:", "/Users/", "/home/"))
        if entry["exists"]:
            assert len(entry["sha256"]) == 64


def test_empty_manifest_is_pending_reproduction() -> None:
    r = validate_submission({})
    assert r["status"] == "pending_reproduction"
    assert set(r["missing_fields"]) == set(REQUIRED_FIELDS)
    assert r["scored"] is False


def test_lag_below_two_is_flagged() -> None:
    manifest = {f: "x" for f in REQUIRED_FIELDS}
    manifest["base_lag_days"] = 0
    r = validate_submission(manifest)
    assert r["status"] == "pending_reproduction"
    assert any("base_lag_days" in issue for issue in r["issues"])


def test_unknown_training_validity_is_flagged() -> None:
    manifest = {f: "x" for f in REQUIRED_FIELDS}
    manifest["training_validity"] = "unknown"
    r = validate_submission(manifest)
    assert r["status"] == "pending_reproduction"
    assert any("training_validity" in issue for issue in r["issues"])


def test_complete_manifest_is_only_eligible_not_scored() -> None:
    manifest = {f: "x" for f in REQUIRED_FIELDS}
    manifest["base_lag_days"] = 2
    manifest["training_validity"] = "valid"
    r = validate_submission(manifest)
    assert r["status"] == "eligible_for_scoring"
    assert r["scored"] is False  # no leaderboard is live


def test_version_chain_satisfies_four_fields() -> None:
    manifest = {f: "x" for f in REQUIRED_FIELDS}
    manifest["version_chain"] = {
        "code_commit": "abc123", "config_hash": "def456",
        "data_version": "sha256", "contract_version": "kplbp-bench/0.1.0",
    }
    manifest["base_lag_days"] = 2
    # version_chain fills the four mapping fields when flat ones are absent.
    for f in ("code_commit", "config_hash", "data_version", "contract_version"):
        del manifest[f]
    r = validate_submission(manifest)
    for f in ("code_commit", "config_hash", "data_version", "contract_version"):
        assert f not in r["missing_fields"]


def test_open_problem_task_is_flagged() -> None:
    manifest = {f: "x" for f in REQUIRED_FIELDS}
    manifest["base_lag_days"] = 2
    manifest["task_id"] = "T08"
    r = validate_submission(manifest)
    assert r["status"] == "pending_reproduction"
    assert any("non-scored" in issue for issue in r["issues"])
