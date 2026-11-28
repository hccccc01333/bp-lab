"""Tests for per-decision replay diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from research.reports.replay_diagnostics import analyze, load, render


def test_load_and_analyze_against_archived_blind_prediction() -> None:
    path = Path("reports/research_lab_v4_blind/BP-A-REC-005/seed_42/predictions.parquet")
    if not path.exists():
        import pytest

        pytest.skip("blind archive not present in this checkout")
    df = load(path)
    assert len(df) == 880
    assert set(df["phase"]) == {"ban", "pick"}
    assert set(df["side"]) == {"blue", "red"}
    result = analyze(df)
    # Must reproduce the archive's headline Top-3 for this seed (0.42727).
    assert abs(result["overall"]["top3"] - 0.42727) < 1e-3
    assert abs(result["overall"]["top1"] - 0.22955) < 1e-3
    assert result["overall"]["n"] == 880
    # phase/side split must cover all decisions.
    assert sum(v["n"] for v in result["by_phase_side"].values()) == 880
    assert "A05" in render(result, model="A05")


def test_expert_index_uses_sorted_hero_ids_not_raw_id(tmp_path) -> None:
    """A synthetic row: expert_index=0 means hero id = min(sorted hero_ids)."""
    from kplbp.paths import HEROES_PARQUET

    hero_ids = sorted(int(h) for h in pd.read_parquet(HEROES_PARQUET)["hero_id"])
    # Put the true expert hero first so it should be Top-1.
    cids = [hero_ids[3], hero_ids[1], hero_ids[2], hero_ids[0]]
    df = pd.DataFrame(
        {
            "decision_id": ["m-g1-s00-blue-ban"],
            "expert_index": [3],
            "candidate_ids": [cids],
            "scores": [[0.4, 0.3, 0.2, 0.1]],
            "ranking": [[1, 2, 3, 4]],
            "phase": ["ban"],
        }
    )
    p = tmp_path / "p.parquet"
    df.to_parquet(p, index=False)
    loaded = load(p)
    assert loaded["expert_rank"].iloc[0] == 1
    assert bool(analyze(loaded)["overall"]["top1"]) is True
