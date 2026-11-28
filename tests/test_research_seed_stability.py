"""Tests for cross-directory seed merging and stability reporting."""

from __future__ import annotations

import json

from research.reports.seed_stability import analyze, merge_per_seed, render


def _write(tmp_path, rel, seeds, *, top3=0.43, delta=0.14, excludes=True):
    d = tmp_path / rel / "BP-A-REC-005"
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment_id": "BP-A-REC-005",
        "per_seed": [
            {
                "seed": s,
                "status": "ok",
                "top3": top3 + 0.001 * s,
                "delta_vs_a01": delta,
                "ci_vs_a01": [0.10, 0.18],
                "ci_excludes_zero": excludes,
            }
            for s in seeds
        ],
    }
    (d / "multi_seed_summary.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def test_merge_dedup_and_analyze(tmp_path) -> None:
    _write(tmp_path, "v4", [42, 43, 44])
    _write(tmp_path, "extra", [44, 45, 46], delta=0.15)  # 44 overridden by extra
    merged = merge_per_seed(tmp_path, ["v4", "extra"])
    assert sorted(merged) == [42, 43, 44, 45, 46]
    assert abs(merged[44]["delta_vs_a01"] - 0.15) < 1e-9

    result = analyze(tmp_path, ["v4", "extra"])
    assert result["n_seeds"] == 5
    assert result["seeds"] == [42, 43, 44, 45, 46]
    assert result["all_seeds_positive_ci"] is True
    assert result["baseline_positive_ci_seeds"] == [42, 43, 44]
    text = render(result, origin="FINAL")
    assert "合并 5 个种子" in text
    assert "A05 / FINAL" in text


def test_analyze_handles_missing_dirs_and_failed_seeds(tmp_path) -> None:
    result = analyze(tmp_path, ["missing"])
    assert result["n_seeds"] == 0
    assert result["all_seeds_positive_ci"] is False
    assert result["top3"]["mean"] is None
    assert "—" in render(result, origin="BLIND")
