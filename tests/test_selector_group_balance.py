"""Unit tests for selector GroupBalance training mechanics (no training required)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import experiment_selector_group_balance as g  # noqa: E402


def test_weighted_listwise_matches_mean_when_unweighted():
    scores = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    y = torch.tensor([2, 0])
    pad = torch.zeros_like(scores, dtype=torch.bool)
    unweighted = g.weighted_listwise(scores, y, pad, None)
    weights = torch.ones(len(y))
    weighted = g.weighted_listwise(scores, y, pad, weights)
    assert torch.allclose(unweighted, weighted)


def test_weighted_listwise_skips_invalid_rows_and_padding():
    scores = torch.tensor([[1.0, 5.0, 0.0], [2.0, 1.0, 3.0]])
    y = torch.tensor([-1, 2])
    pad = torch.tensor([[False, False, True], [False, False, False]])
    weights = torch.tensor([100.0, 1.0])
    val = g.weighted_listwise(scores, y, pad, weights)
    assert torch.isfinite(val)
    assert abs(float(val) - float(g.weighted_listwise(scores, y, pad, None))) < 1e-6


def test_group_weights_equalize_group_mass():
    rows = [{"di": i} for i in range(6)]
    league = np.array(["a", "a", "a", "b", "b", "c"])
    w = g.group_weights(rows, league)
    for group in ("a", "b", "c"):
        idx = [i for i, r in enumerate(rows) if league[r["di"]] == group]
        assert abs(float(w[idx].sum()) - len(w) / 3.0) < 1e-5


def test_pre_registered_cutoffs_and_arms():
    assert g.CUTOFFS == ["2025-09-01", "2026-01-01", "2026-04-01", "2026-06-01", "2026-08-01"]
    assert g.ARMS == ("ERM", "GroupBalance")
    assert len(g.LOTO_IDS) == 8
