"""Offline tests for rework-aware training data variants."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _game(hero_ids: list[int]) -> pd.DataFrame:
    ids = np.array(hero_ids, dtype=np.int64)
    return pd.DataFrame(
        {
            "match_id": ["m1"],
            "game_no": [1],
            "picks_blue": [ids],
            "picks_red": [np.array([201, 202], dtype=np.int64)],
            "bans_blue": [np.array([301], dtype=np.int64)],
            "bans_red": [np.array([401], dtype=np.int64)],
            "picks_blue_names": [np.array(["a", "b"], dtype=object)],
            "picks_red_names": [np.array(["c", "d"], dtype=object)],
            "bans_blue_names": [np.array(["e"], dtype=object)],
            "bans_red_names": [np.array(["f"], dtype=object)],
        }
    )


def test_variants_mask_and_weight():
    from build_rework_variants import build

    games = _game([101, 102])
    hero, soft, both = build(games, [[101]])
    assert list(hero.picks_blue.iloc[0]) == [0, 102]
    assert list(hero.picks_blue_names.iloc[0]) == ["LEGACY", "b"]
    assert "sample_weight" not in hero.columns
    assert abs(float(soft.sample_weight.iloc[0]) - (1 - 0.5 / 17)) < 1e-6
    assert list(both.picks_blue.iloc[0]) == [0, 102]
    assert "sample_weight" in both.columns


def test_draft_state_skip():
    from kplbp.env.draft import DraftState, HeroTable

    table = HeroTable(
        hero_ids=tuple(range(100, 110)),
        names=tuple(str(i) for i in range(100, 110)),
        meta_pick_rate=np.zeros(10, dtype=np.float32),
        meta_ban_rate=np.zeros(10, dtype=np.float32),
        role_onehot=np.zeros((10, 6), dtype=np.float32),
    )
    state = DraftState(hero_table=table, rules_ban_count=5)
    step0 = state.step
    state.skip()
    assert state.step == step0 + 1
    assert state.blue_picks == [] and state.blue_bans == []
