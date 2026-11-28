"""Unit tests for the LOTO experiment helpers (no model training)."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import experiment_loto_selector as loto  # noqa: E402


def _data(n=6):
    return {
        "actions": torch.arange(n),
        "phases": [0, 1, 2, 3, 0, 1],
        "series_ids": ["s1", "s1", "s2", "s2", "s3", "s3"],
        "game_nos": [1, 1, 1, 1, 1, 1],
        "sides": torch.zeros(n, dtype=torch.long),
        "dates": np.array(["2025-01-01"] * n, dtype="datetime64[ns]"),
        "meta_pick": torch.zeros(4),  # global, must not be sliced
    }


def test_subset_data_slices_only_decision_axis():
    d = _data()
    sub = loto.subset_data(d, np.array([1, 4]))
    assert sub["actions"].tolist() == [1, 4]
    assert sub["phases"] == [1, 0]
    assert sub["series_ids"] == ["s1", "s3"]
    assert list(sub["dates"]) == list(d["dates"][[1, 4]])
    assert sub["meta_pick"].shape == d["meta_pick"].shape


def test_make_splits_remaps_di_and_filters_leagues():
    d = _data()
    league = np.array(["20250001", "20250001", "20250002", "20250002",
                       "20250003", "20250003"], dtype=object)
    rows = [{"di": i, "ph": d["phases"][i]} for i in range(6)]
    splits = loto.make_splits(d, rows, league, "20250003", "20250002")
    assert len(splits["train"][0]) == 2
    assert [r["di"] for r in splits["train"][0]] == [0, 1]
    assert len(splits["val"][0]) == 2
    assert [r["di"] for r in splits["val"][0]] == [0, 1]
    assert len(splits["test"][0]) == 2
    assert [r["di"] for r in splits["test"][0]] == [0, 1]
    assert splits["test"][1]["actions"].tolist() == [4, 5]


def test_make_splits_forward_only_uses_earlier_tournaments():
    d = _data()
    league = np.array(["20250001", "20250001", "20250002", "20250002",
                       "20250003", "20250003"], dtype=object)
    rows = [{"di": i, "ph": 0} for i in range(6)]
    # forward fold: test 20250003, val 20250002, train must be ONLY 20250001
    splits = loto.make_splits(d, rows, league, "20250003", "20250002",
                              train_lids=["20250001"])
    assert splits["train"][1]["actions"].tolist() == [0, 1]
    assert splits["val"][1]["actions"].tolist() == [2, 3]
    assert splits["test"][1]["actions"].tolist() == [4, 5]


def test_cluster_boot_delta_sign_and_ci():
    st = loto.cluster_boot_delta(np.array([0.01, 0.02, 0.005, -0.01, 0.02, 0.015, 0.03, 0.0]))
    assert st["folds"] == 8
    assert st["sign_positive"] == 6
    assert abs(st["delta"] - np.mean([0.01, 0.02, 0.005, -0.01, 0.02, 0.015, 0.03, 0.0])) < 1e-9
    assert st["ci95"][0] < st["delta"] < st["ci95"][1]
    strong = loto.cluster_boot_delta(np.full(8, 0.02))
    assert strong["ci95"][0] > 0
    assert strong["sign_positive"] == 8


def test_jsonable_strips_hit_vectors():
    entry = {"ens_top3": 0.5, "_hits3": np.array([1, 0, 1])}
    r = {"folds": {"x": {"phases": {"ban": {"v31raw": entry}}}}}
    out = loto.jsonable(r)
    assert "_hits3" not in out["folds"]["x"]["phases"]["ban"]["v31raw"]
    assert out["folds"]["x"]["phases"]["ban"]["v31raw"]["ens_top3"] == 0.5


def test_write_report_contains_rule_and_verdicts(tmp_path):
    report = {
        "protocol": "leave-one-tournament-out", "seeds": [42, 43], "elapsed_sec": 1,
        "tournaments": [{"id": "20250001", "name": "25 春季赛", "n_decisions": 100}],
        "summary": {"ban": {"v29np": {
            "mean_top3_unweighted": 0.5, "mean_top3_by_n": 0.5,
            "per_fold_top3": {"20250001": 0.5}, "vs_v29np": None, "deltas_by_fold": None,
        }, "v31raw": {
            "mean_top3_unweighted": 0.52, "mean_top3_by_n": 0.52,
            "per_fold_top3": {"20250001": 0.52},
            "vs_v29np": {"delta": 0.02, "ci95": [0.01, 0.03], "folds": 1,
                         "sign_positive": 1, "passes_rule": False},
            "deltas_by_fold": {"20250001": 0.02},
        }}},
    }
    out = tmp_path / "r.md"
    loto.write_report(report, out)
    text = out.read_text(encoding="utf-8")
    assert "预注册决策规则" in text
    assert "v31raw" in text and "FAIL" in text
    assert "cluster bootstrap" in text
