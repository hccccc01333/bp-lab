"""Draft-value model and meta-prior tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from kplbp.env.draft import DraftState, HeroTable, N_GLOBAL_FEATURES, N_HERO_FEATURES
from kplbp.env.series import SeriesConfig, SeriesState
from kplbp.env.simulator import ConstantSimulator
from kplbp.env.value import HeroValueModel, _rank01
from kplbp.rl.opponents import MetaOpponent, RandomOpponent
from kplbp.rl.prior import meta_prior_logits


def _synthetic_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"hero_id": 1, "hero_name": "A", "role": "对抗路", "pick_rate": 0.9, "ban_rate": 0.9},
            {"hero_id": 2, "hero_name": "B", "role": "打野", "pick_rate": 0.7, "ban_rate": 0.7},
            {"hero_id": 3, "hero_name": "C", "role": "中路", "pick_rate": 0.5, "ban_rate": 0.5},
            {"hero_id": 4, "hero_name": "D", "role": "发育路", "pick_rate": 0.3, "ban_rate": 0.3},
            {"hero_id": 5, "hero_name": "E", "role": "游走", "pick_rate": 0.1, "ban_rate": 0.1},
            {"hero_id": 6, "hero_name": "F", "role": "对抗路", "pick_rate": 0.05, "ban_rate": 0.05},
        ]
    )


@pytest.fixture()
def value_model() -> HeroValueModel:
    frame = _synthetic_frame()
    table = HeroTable.from_frame(frame, frame["hero_id"].tolist())
    return HeroValueModel.from_frame(frame, table.hero_ids)


def test_role_coverage(value_model: HeroValueModel):
    # One hero from each of the five lanes -> full coverage.
    assert value_model.role_coverage([1, 2, 3, 4, 5]) == pytest.approx(1.0)
    # Five heroes from one lane -> 1/5 coverage.
    assert value_model.role_coverage([1, 6, 1, 6, 1]) == pytest.approx(0.2)


def test_rank01_averages_ties():
    ranks = _rank01(np.array([0.0, 0.0, 0.0, 1.0]))
    # The three zeros share the average of ordinal ranks 0, 1, 2 -> 1/3.
    assert ranks[:3] == pytest.approx([1 / 3] * 3)
    assert ranks[3] == pytest.approx(1.0)


def test_rank01_constant_vector_is_neutral():
    # No hero can be ranked above another: every value is the same.
    assert np.allclose(_rank01(np.zeros(9)), 0.5)


def test_rank01_bounds_and_order():
    ranks = _rank01(np.array([3.0, 1.0, 2.0, 5.0, 4.0]))
    assert list(ranks) == pytest.approx([0.5, 0.0, 0.25, 1.0, 0.75])


def test_rank01_empty_and_single():
    assert _rank01(np.array([], dtype=float)).size == 0
    assert np.array_equal(_rank01(np.array([7.0])), np.ones(1))


def test_value_model_identical_rates_give_identical_values():
    frame = pd.DataFrame(
        [
            {"hero_id": 1, "hero_name": "A", "role": "对抗路", "pick_rate": 0.1, "ban_rate": 0.2},
            {"hero_id": 2, "hero_name": "B", "role": "打野", "pick_rate": 0.1, "ban_rate": 0.2},
            {"hero_id": 3, "hero_name": "C", "role": "中路", "pick_rate": 0.1, "ban_rate": 0.2},
        ]
    )
    model = HeroValueModel.from_frame(frame, frame["hero_id"].tolist())
    assert np.allclose(model.hero_value, model.hero_value[0])


def test_comp_value_ordering(value_model: HeroValueModel):
    strong = value_model.comp_value([1, 2, 3, 4, 5])
    weak = value_model.comp_value([6, 6, 6, 6, 6])
    assert strong > weak


def test_value_margin_sign(value_model: HeroValueModel):
    margin = value_model.value_margin([1, 2, 3, 4, 5], [6, 6, 6, 6, 6])
    assert margin > 0
    assert value_model.value_margin([6, 6, 6, 6, 6], [1, 2, 3, 4, 5]) < 0


def test_meta_prior_shape_and_mask(value_model: HeroValueModel):
    table = HeroTable.from_frame(_synthetic_frame(), value_model.hero_ids)
    state = DraftState(hero_table=table, rules_ban_count=5, fearless=True, bo=7)
    obs = state.observe()
    hf = torch.as_tensor(obs.hero_features[None], dtype=torch.float32)
    gf = torch.as_tensor(obs.global_features[None], dtype=torch.float32)
    mask = torch.as_tensor(obs.mask[None], dtype=torch.bool)
    logits = meta_prior_logits(hf, gf, mask)
    assert logits.shape == (1, table.n_heroes)
    # Invalid actions are masked to a large negative value.
    assert (logits[0, ~mask[0]] < -1e8).all()
    probs = torch.softmax(logits[0], dim=-1)
    assert probs.sum().item() == pytest.approx(1.0, abs=1e-5)


def test_meta_opponent_returns_legal_action(value_model: HeroValueModel):
    table = HeroTable.from_frame(_synthetic_frame(), value_model.hero_ids)
    state = DraftState(hero_table=table, rules_ban_count=5, fearless=True, bo=7)
    obs = state.observe()
    rng = np.random.default_rng(0)
    action = MetaOpponent().act(obs, rng)
    assert obs.mask[action]


def test_series_value_margin_is_recorded():
    # A 4-ban draft consumes 18 distinct heroes, so the test pool must be
    # larger than the 6-hero value-model fixture.
    roles = ["对抗路", "打野", "中路", "发育路", "游走"]
    frame = pd.DataFrame(
        [
            {
                "hero_id": 100 + i,
                "hero_name": f"H{i}",
                "role": roles[i % len(roles)],
                "pick_rate": 0.9 - 0.02 * i,
                "ban_rate": 0.8 - 0.02 * i,
            }
            for i in range(20)
        ]
    )
    table = HeroTable.from_frame(frame, frame["hero_id"].tolist())
    vm = HeroValueModel.from_frame(frame, table.hero_ids)
    sim = ConstantSimulator(blue_edge=0.0)
    series = SeriesState(
        hero_table=table,
        simulator=sim,
        config=SeriesConfig(bo=1, ban_count=4, value_model=vm),
        rng=np.random.default_rng(0),
        first_blue="A",
        blue_team="A",
    )
    rng = np.random.default_rng(1)
    while not series.done:
        series.step(int(rng.choice(np.flatnonzero(series.legal_mask()))))
    assert series.history
    assert series.history[0]["value_margin_blue"] is not None
    assert isinstance(series.history[0]["value_margin_blue"], float)
