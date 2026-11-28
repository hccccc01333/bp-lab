"""Tests for the evidence-only formal-study aggregator."""

from __future__ import annotations

from research.reports.formal_summary import a02_stability, render


def _cell(delta: float | None, *, positive_ci: bool) -> dict:
    per_seed = [
        {
            "seed": 42,
            "ci_excludes_zero": positive_ci,
            "delta_vs_a01": delta if delta is not None else 0.0,
        }
    ]
    return {
        "values": {"top3": {"mean": 0.2, "sd": 0.01}},
        "paired_vs_a01": {"delta": {"mean": delta}},
        "per_seed": per_seed,
        "verdict_counts": {"no_gain": 1},
    }


def test_render_handles_missing_cells_and_null_delta() -> None:
    summary = {
        "origins": ["R1", "FINAL"],
        "methods": ["A01", "A02"],
        "cells": {
            ("FINAL", "A01"): {
                "values": {"top3": {"mean": 0.3, "sd": 0.0}},
                "paired_vs_a01": {},
                "per_seed": [],
                "verdict_counts": {},
            }
        },
        "a02_stability": {"status": "insufficient_evidence", "reasons": ["A02 incomplete"]},
    }
    text = render(summary)
    assert "| FINAL | A02 LightGBM Ranking | — | — | — | 未完成 |" in text
    assert "insufficient_evidence" in text
    assert "pending_reproduction" in text


def test_a02_stability_requires_all_seeds_and_all_origins() -> None:
    complete = {
        ("FINAL", "A02"): _cell(0.1, positive_ci=True),
        ("R1", "A02"): _cell(0.05, positive_ci=True),
        ("R2", "A02"): _cell(0.02, positive_ci=False),
        ("R3", "A02"): _cell(0.03, positive_ci=True),
        ("BLIND", "A02"): _cell(0.04, positive_ci=True),
    }
    assert a02_stability(complete)["status"] == "supports_improvement"
    reversed_blind = dict(complete)
    reversed_blind[("BLIND", "A02")] = _cell(-0.05, positive_ci=True)
    result = a02_stability(reversed_blind)
    assert result["status"] == "insufficient_evidence"
    assert any("BLIND" in r for r in result["reasons"])
    assert a02_stability({})["status"] == "insufficient_evidence"
