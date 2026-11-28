"""Regression tests for the BO7 blind-test state model (P0 review findings)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bo7_blind_20261119 import BlindPickForSelector  # noqa: E402
from kplbp.env.draft import N_ROLES, DraftState  # noqa: E402


class _Table:
    def __init__(self, ids):
        self.hero_ids = list(ids)
        self.meta_pick_rate = [0.0] * len(ids)
        self.meta_ban_rate = [0.0] * len(ids)
        self.role_onehot = np.zeros((len(ids), N_ROLES), dtype=np.float32)
        self.n_heroes = len(ids)


@pytest.fixture
def table():
    return _Table(list(range(1, 21)))


def _legal_id(state):
    mask = state.legal_mask()
    return int(state.hero_table.hero_ids[next(i for i, ok in enumerate(mask) if ok)])


def test_fearless_pool_follows_team_not_side(table):
    """Hero used by team A in game 1 (blue) stays blocked for A in game 2
    (now red), while team B (blue in game 2) may still use it."""
    hero = 10  # higher id so the four bans cannot consume it
    g1 = DraftState(hero_table=table, rules_ban_count=5, fearless=True,
                    bo=7, game_index=1)
    for _ in range(4):  # four bans
        g1.apply_hero_id(_legal_id(g1))
    g1.apply_hero_id(hero)  # blue's first pick
    assert hero in g1.picks("blue")

    team_a_used = set(g1.picks("blue"))  # team A used hero in game 1
    # In game 2 team A is red, team B is blue.
    g2 = DraftState(hero_table=table, rules_ban_count=5, fearless=True,
                    bo=7, game_index=2, blue_used=set(), red_used=team_a_used)
    g2.step = 4  # blue pick
    assert g2.current_side == "blue"
    assert g2.is_legal_hero_id(hero), "opponent-used hero must be legal to pick"
    g2.step = 5  # red pick
    assert g2.current_side == "red"
    assert not g2.is_legal_hero_id(hero), "own team's used hero must stay blocked"


def test_ban_mask_blocks_opponent_used_only(table):
    hero_own, hero_opp = 5, 6
    st = DraftState(hero_table=table, rules_ban_count=5, fearless=True,
                    bo=7, game_index=2,
                    blue_used={hero_own}, red_used={hero_opp})
    st.step = 0  # blue ban
    assert st.is_legal_hero_id(hero_own), "own-used hero is legal to ban"
    assert not st.is_legal_hero_id(hero_opp), "KPL 6.2 bans block opponent-used heroes"


def test_game7_blind_allows_mirror_and_ignores_series_pool(table):
    side_seq = ["blue", "red", "blue"]
    st = BlindPickForSelector(table, "A", "B", [3, 3], side_seq)
    st.apply_hero_id(1)  # blue picks 1
    assert st.current_side == "red"
    # red may mirror blue's pick; blue may not repeat its own
    mask_red = st.legal_mask()
    assert mask_red[0], "hero 1 must be legal for red (mirror allowed)"
    st.apply_hero_id(2)  # red picks 2
    assert st.current_side == "blue"
    mask_blue = st.legal_mask()
    assert not mask_blue[0], "blue cannot repeat its own game-7 pick"
    assert mask_blue[1], "blue may pick a hero red already picked"
    assert st.bans("blue") == [] and st.bans("red") == []
    assert st._phase_index() == 3
    assert st.observe().mask is not None
