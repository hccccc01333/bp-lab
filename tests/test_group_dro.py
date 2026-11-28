"""Unit tests for the Group DRO experiment mechanics (no training required)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import experiment_group_dro as g  # noqa: E402


def test_objectives_on_two_groups():
    losses = torch.tensor([1.0, 2.0, 3.0, 4.0])
    gidx = torch.tensor([0, 0, 1, 1])
    q = np.array([0.5, 0.5])

    erm, _, _ = g.objective(losses, gidx, "ERM", q, 0.05, 0.1, 2)
    assert abs(float(erm) - 2.5) < 1e-6

    gb, _, _ = g.objective(losses, gidx, "GroupBalance", q, 0.05, 0.1, 2)
    assert abs(float(gb) - 2.5) < 1e-6  # (1.5 + 3.5)/2

    cvar, _, _ = g.objective(losses, gidx, "CVaR", q, 0.5, 0.1, 2)
    assert abs(float(cvar) - 4.0) < 1e-6  # worst ceil(0.5*4)=2

    dro, q_new, _ = g.objective(losses, gidx, "GroupDRO", q, 0.05, 0.1, 2)
    assert abs(float(dro) - 2.5) < 1e-6  # uniform q
    assert np.all(q_new == q)  # q updated by caller, not inside objective
    q_new[0] *= np.exp(0.05 * 1.5)
    q_new[1] *= np.exp(0.05 * 3.5)
    q_new /= q_new.sum()
    assert q_new[1] > q_new[0]


def test_cvar_single_group_is_max():
    losses = torch.tensor([1.0, 4.0, 2.0])
    gidx = torch.zeros(3, dtype=torch.long)
    val, _, _ = g.objective(losses, gidx, "CVaR", np.array([1.0]), 1.0, 1 / 3, 1)
    assert abs(float(val) - 4.0) < 1e-6


def test_verdict_rules():
    summary = {"R": {"n_folds": 5, "erm_worst_mean": 0.2, "paired_vs_erm": {
        "GroupDRO": {
            "worst": {"delta": 0.01, "ci95": [0.002, 0.02], "sign_positive": 4, "folds": 5},
            "overall": {"delta": -0.002, "ci95": [-0.006, 0.001], "sign_positive": 2, "folds": 5},
        }}}}
    assert g.verdict_of(summary, "R")["status"] == "positive_evidence"
    summary["R"]["paired_vs_erm"]["GroupDRO"]["overall"]["ci95"][0] = -0.02
    assert g.verdict_of(summary, "R")["status"] == "guarded_negative"
    summary["R"]["paired_vs_erm"]["GroupDRO"]["worst"]["ci95"][0] = -0.001
    assert g.verdict_of(summary, "R")["status"] == "no_evidence"


def test_cutoffs_are_pre_registered():
    assert g.CUTOFFS == ["2025-09-01", "2026-01-01", "2026-04-01", "2026-06-01", "2026-08-01"]
    assert len(g.TOURNAMENTS) == 8
    assert g.ARMS == ("ERM", "GroupDRO", "CVaR", "GroupBalance", "BalancedSampling")
