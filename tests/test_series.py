"""Series-level tests: BO7, game 7 blind pick, used pools."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kplbp.env.blind import BlindPickState
from kplbp.env.draft import HeroTable
from kplbp.env.series import SeriesConfig, SeriesState, make_series
from kplbp.env.simulator import ConstantSimulator
from kplbp.models.outcome import FeatureSpec
from kplbp.paths import HEROES_PARQUET, MODELS_DIR


@pytest.fixture(scope="module")
def hero_table() -> HeroTable:
    heroes = pd.read_parquet(HEROES_PARQUET)
    spec = FeatureSpec.load(MODELS_DIR / "feature_spec.json")
    return HeroTable.from_frame(heroes, spec.hero_ids)


def _random_series(hero_table, seed=0, bo=7):
    rng = np.random.default_rng(seed)
    sim = ConstantSimulator(blue_edge=0.05)
    series = make_series(
        hero_table,
        sim,
        bo=bo,
        ban_count=5,
        seed=seed,
        first_blue="A",
        elo_diff_ab=0.0,
    )
    while not series.done:
        mask = series.legal_mask()
        assert mask.any()
        series.step(int(rng.choice(np.flatnonzero(mask))))
    return series


def test_bo7_series_finishes(hero_table):
    series = _random_series(hero_table, seed=1, bo=7)
    assert series.done
    assert series.series_winner in ("A", "B")
    assert max(series.score.values()) == 4
    assert len(series.history) <= 7
    # Every non-blind game must update the used pools.
    for h in series.history:
        if not h["blind"]:
            assert len(h["blue_picks"]) == 5
            assert len(h["red_picks"]) == 5


def test_bo7_game7_is_blind(hero_table):
    sim = ConstantSimulator(blue_edge=0.0)
    series = SeriesState(
        hero_table=hero_table,
        simulator=sim,
        config=SeriesConfig(bo=7, ban_count=5),
        rng=np.random.default_rng(0),
        score={"A": 3, "B": 3},
        used={"A": set(), "B": set()},
        game_index=7,
        first_blue="A",
        blue_team="A",
    )
    assert isinstance(series.draft, BlindPickState)
    rng = np.random.default_rng(2)
    while not series.done:
        mask = series.legal_mask()
        series.step(int(rng.choice(np.flatnonzero(mask))))
    assert series.done
    assert series.history[-1]["blind"] is True
    assert len(series.history) == 1
    assert max(series.score.values()) == 4


def test_blind_allows_mirror(hero_table):
    state = BlindPickState(hero_table=hero_table)
    hid = hero_table.hero_ids[0]
    state.apply_hero_id(hid)
    # Blue picks the same hero in its remaining slots is illegal...
    assert not state.is_legal(state._hero_pos[hid])
    # ...but red may still pick it once the turn passes.
    for _ in range(4):
        state.apply(int(np.flatnonzero(state.legal_mask())[0]))
    assert state.current_side == "red"
    assert state.is_legal(state._hero_pos[hid])


def test_observation_shapes(hero_table):
    series = make_series(hero_table, ConstantSimulator(), bo=5, ban_count=4, seed=3)
    obs = series.observe()
    assert obs.hero_features.shape[0] == hero_table.n_heroes
    assert obs.mask.sum() == hero_table.n_heroes
    assert obs.action_type == "ban"
    assert obs.side == "blue"


def _finish_one_game(series):
    rng = np.random.default_rng(7)
    start = series.game_index
    while series.draft is not None and not series.draft.done and series.game_index == start:
        mask = series.legal_mask()
        series.step(int(rng.choice(np.flatnonzero(mask))))


def test_loser_chooses_next_side_manual(hero_table):
    series = make_series(
        hero_table,
        ConstantSimulator(blue_edge=0.0),
        bo=7,
        ban_count=5,
        seed=4,
        first_blue="A",
        auto_side_choice=False,
    )
    _finish_one_game(series)
    assert series.pending_side_team is not None
    assert series.pending_side_team == series.history[-1]["loser"]
    assert series.draft is None
    team = series.pending_side_team
    series.choose_side(team, "blue")
    assert series.blue_team == team
    assert series.pending_side_team is None
    assert series.game_index == 2


def test_loser_defaults_to_red(hero_table):
    series = make_series(
        hero_table,
        ConstantSimulator(blue_edge=0.0),
        bo=7,
        ban_count=5,
        seed=5,
        first_blue="A",
        auto_side_choice=True,
        loser_default_side="red",
    )
    _finish_one_game(series)
    loser = series.history[-1]["loser"]
    assert series.blue_team != loser
    assert series.game_index == 2


def test_first_to_three_chooses_game7_side(hero_table):
    series = SeriesState(
        hero_table=hero_table,
        simulator=ConstantSimulator(blue_edge=0.0),
        config=SeriesConfig(bo=7, ban_count=5, auto_side_choice=False),
        rng=np.random.default_rng(6),
        score={"A": 3, "B": 2},
        used={"A": set(), "B": set()},
        game_index=6,
        first_blue="A",
        blue_team="A",
        first_to_three="A",
    )
    _finish_one_game(series)
    assert series.score == {"A": 3, "B": 3}
    assert series.pending_side_team == "A"
    assert series.pending_side_kind == "game7"
    series.choose_side("A", "blue")
    assert isinstance(series.draft, BlindPickState)
    assert series.blue_team == "A"
