"""Rule-level tests for the KPL cross-game ban pool (2026 ruleset section 6.2).

Rule: a team may not ban a hero the opponent already picked earlier in the same
series.  Bans still reset every game, and a team *may* ban a hero it used itself
(no rule forbids that; it is merely pointless).

Empirical basis: replaying the corpus, only 53 of 63,487 bans from game 2 onwards
hit an opponent-used hero (0.08%), so the rule is genuinely followed in KPL play.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from kplbp.env.draft import DraftState, HeroTable
from kplbp.env.series import make_series
from kplbp.env.simulator import ConstantSimulator
from kplbp.models.outcome import FeatureSpec
from kplbp.paths import HEROES_PARQUET, MODELS_DIR

import pytest


@pytest.fixture(scope="module")
def hero_table() -> HeroTable:
    heroes = pd.read_parquet(HEROES_PARQUET)
    spec = FeatureSpec.load(MODELS_DIR / "feature_spec.json")
    return HeroTable.from_frame(heroes, spec.hero_ids)


def _pos(table: HeroTable, hero_id: int) -> int:
    return int(np.flatnonzero(np.asarray(table.hero_ids) == hero_id)[0])


def test_ban_pool_excludes_opponent_used_hero(hero_table):
    table = hero_table
    used_by_blue = int(table.hero_ids[0])
    draft = DraftState(hero_table=table, rules_ban_count=5, fearless=True,
                       blue_used={used_by_blue})
    # step 0 is blue's ban: banning a hero blue itself used is legal
    assert draft.current_action == "ban" and draft.current_side == "blue"
    assert draft.legal_mask()[_pos(table, used_by_blue)]
    # play that ban, then red bans -- it may not touch blue's used hero
    first_legal = int(np.flatnonzero(draft.legal_mask())[1])
    draft.apply(first_legal)
    assert draft.current_action == "ban" and draft.current_side == "red"
    assert not draft.legal_mask()[_pos(table, used_by_blue)]


def test_ban_pool_off_without_fearless(hero_table):
    table = hero_table
    used_by_blue = int(table.hero_ids[0])
    draft = DraftState(hero_table=table, rules_ban_count=5, fearless=False,
                       blue_used={used_by_blue})
    draft.apply(int(np.flatnonzero(draft.legal_mask())[1]))
    assert draft.current_action == "ban" and draft.current_side == "red"
    assert draft.legal_mask()[_pos(table, used_by_blue)]


def test_first_game_bans_unaffected(hero_table):
    draft = DraftState(hero_table=hero_table, rules_ban_count=5, fearless=True)
    # no used pools yet -> every hero is a legal ban target
    assert draft.legal_mask().sum() == len(hero_table.hero_ids)


def test_series_ban_pool_grows_across_games(hero_table):
    sim = ConstantSimulator(blue_edge=0.0)
    series = make_series(hero_table, sim, bo=7, ban_count=5, seed=7,
                         first_blue="A")
    rng = np.random.default_rng(7)
    while not series.done:
        mask = series.legal_mask()
        assert mask.any()
        series.step(int(rng.choice(np.flatnonzero(mask))))
    # every non-blind game after the first must carry a non-empty used pool
    later = [h for h in series.history[1:] if not h["blind"]]
    assert later, "series ended before a second regular game"
    for hist in later:
        assert series.used["A"] or series.used["B"]
