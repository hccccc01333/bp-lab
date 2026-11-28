"""Rule-level tests for the single-game draft environment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kplbp.env.draft import (
    DraftState,
    HeroTable,
    N_GLOBAL_FEATURES,
    N_HERO_FEATURES,
    build_sequence,
    build_sequence_ranked_5,
    replay_sets,
)
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, MODELS_DIR
from kplbp.models.outcome import FeatureSpec


@pytest.fixture(scope="module")
def hero_table() -> HeroTable:
    heroes = pd.read_parquet(HEROES_PARQUET)
    spec = FeatureSpec.load(MODELS_DIR / "feature_spec.json")
    return HeroTable.from_frame(heroes, spec.hero_ids)


def test_sequence_counts():
    for ban_count, n_steps in ((4, 18), (5, 20)):
        seq = build_sequence(ban_count)
        assert len(seq) == n_steps
        assert sum(1 for a, _ in seq if a == "ban") == 2 * ban_count
        assert sum(1 for a, _ in seq if a == "pick") == 10
        assert sum(1 for a, s in seq if a == "ban" and s == "blue") == ban_count
        assert sum(1 for a, s in seq if a == "pick" and s == "blue") == 5
        assert seq[0] == ("ban", "blue")
        assert seq[-1] == ("pick", "red")


def test_full_draft_is_legal_and_complete(hero_table: HeroTable):
    rng = np.random.default_rng(0)
    state = DraftState(hero_table=hero_table, rules_ban_count=5, fearless=True, bo=1)
    while not state.done:
        mask = state.legal_mask()
        assert mask.any(), f"no legal action at step {state.step}"
        legal = np.flatnonzero(mask)
        state.apply(int(rng.choice(legal)))
    blue, red = state.final_lineups()
    assert len(blue) == 5 and len(red) == 5
    assert len(state.blue_bans) == 5 and len(state.red_bans) == 5
    all_heroes = blue + red + state.blue_bans + state.red_bans
    assert len(all_heroes) == len(set(all_heroes))


def test_fearless_blocks_only_own_previous_pick(hero_table: HeroTable):
    hid = hero_table.hero_ids[0]
    other = hero_table.hero_ids[1]
    state = DraftState(
        hero_table=hero_table,
        rules_ban_count=5,
        fearless=True,
        bo=7,
        game_index=2,
        blue_used={hid},
        red_used=set(),
    )
    # First action is a blue ban; a previously picked hero may still be banned.
    assert state.current_action == "ban"
    assert state.is_legal(state._hero_pos[hid])
    # Ban a different hero so the used hero stays available to red later.
    state.apply(state._hero_pos[other])

    def advance_without(hid: int, action: str, side: str) -> None:
        while not (state.current_action == action and state.current_side == side):
            mask = state.legal_mask()
            candidates = [i for i in np.flatnonzero(mask) if hero_table.hero_ids[i] != hid]
            assert candidates, "test setup unexpectedly exhausted non-target heroes"
            state.apply(int(candidates[0]))

    # Advance to the first blue pick without touching the used hero.
    advance_without(hid, "pick", "blue")
    assert not state.is_legal(state._hero_pos[hid]), "blue cannot re-pick its own used hero"

    # Red has not used the hero and may still pick it.
    advance_without(hid, "pick", "red")
    assert state.is_legal(state._hero_pos[hid]), "cross-team reuse must be legal"


def test_replay_historical_game(hero_table: HeroTable):
    games = pd.read_parquet(GAMES_PARQUET)
    candidates = games[(games["ban_count"] == 4) & (games["year"] == 2021)]
    # The archived corpus contains retired hero ids that are absent from the
    # older feature_spec.json action space used by this fixture.  Pick the
    # first historical game whose heroes are all representable, instead of
    # depending on the corpus row order.
    sets = ("picks_blue", "picks_red", "bans_blue", "bans_red")
    known = set(hero_table.hero_ids)
    eligible = candidates[
        candidates.apply(
            lambda r: all(int(h) in known for col in sets for h in r[col]), axis=1
        )
    ]
    assert not eligible.empty, "no historical game fits the test hero action space"
    row = eligible.iloc[0]
    state = replay_sets(
        hero_table,
        blue_picks=row["picks_blue"],
        red_picks=row["picks_red"],
        blue_bans=row["bans_blue"],
        red_bans=row["bans_red"],
        ban_count=4,
        fearless=False,
    )
    assert state.done
    assert set(state.blue_picks) == set(row["picks_blue"])
    assert set(state.red_picks) == set(row["picks_red"])
    assert set(state.blue_bans) == set(row["bans_blue"])
    assert set(state.red_bans) == set(row["bans_red"])


def test_observation_shapes_and_mask(hero_table: HeroTable):
    state = DraftState(hero_table=hero_table, rules_ban_count=5, fearless=True, bo=7, game_index=3)
    obs = state.observe()
    H = hero_table.n_heroes
    assert obs.hero_features.shape == (H, N_HERO_FEATURES)
    assert obs.global_features.shape == (N_GLOBAL_FEATURES,)
    assert obs.mask.shape == (H,)
    assert obs.mask.sum() == H
    assert obs.action_type == "ban"
    assert obs.side == "blue"


def test_clone_is_independent(hero_table: HeroTable):
    state = DraftState(hero_table=hero_table, rules_ban_count=5, fearless=True, bo=7)
    clone = state.clone()
    idx = int(np.flatnonzero(state.legal_mask())[0])
    clone.apply(idx)
    assert state.step == 0
    assert clone.step == 1
    assert len(state.blue_bans) + len(state.red_bans) == 0
    assert len(clone.blue_bans) + len(clone.red_bans) == 1


def test_ban_count_four_sequence(hero_table: HeroTable):
    state = DraftState(hero_table=hero_table, rules_ban_count=4, fearless=True, bo=3)
    rng = np.random.default_rng(1)
    while not state.done:
        state.apply(int(rng.choice(np.flatnonzero(state.legal_mask()))))
    assert len(state.blue_bans) == 4
    assert len(state.red_bans) == 4
    assert len(state.blue_picks) == 5
    assert len(state.red_picks) == 5


def test_ranked_5_sequence_counts():
    seq = build_sequence_ranked_5()
    assert len(seq) == 20
    assert sum(1 for a, _ in seq if a == "ban") == 10
    assert sum(1 for a, _ in seq if a == "pick") == 10
    assert seq[:6] == [
        ("ban", "blue"), ("ban", "red"),
        ("ban", "blue"), ("ban", "red"),
        ("ban", "blue"), ("ban", "red"),
    ]
    assert seq[-8:] == [
        ("ban", "red"), ("ban", "blue"),
        ("ban", "red"), ("ban", "blue"),
        ("pick", "red"), ("pick", "blue"),
        ("pick", "blue"), ("pick", "red"),
    ]


def test_ranked_5_full_draft(hero_table: HeroTable):
    rng = np.random.default_rng(7)
    state = DraftState(
        hero_table=hero_table,
        rules_ban_count=5,
        fearless=True,
        sequence_template="ranked_5",
    )
    while not state.done:
        state.apply(int(rng.choice(np.flatnonzero(state.legal_mask()))))
    assert len(state.blue_bans) == 5 and len(state.red_bans) == 5
    assert len(state.blue_picks) == 5 and len(state.red_picks) == 5
    assert len(set(state.blue_picks + state.red_picks + state.blue_bans + state.red_bans)) == 20


def test_phase_index_labels(hero_table: HeroTable):
    """KPL 5-ban phases: 4 bans, 6 picks, 6 bans, 4 picks."""
    rng = np.random.default_rng(7)
    state = DraftState(hero_table=hero_table, rules_ban_count=5, fearless=True, bo=1)
    phases = []
    while not state.done:
        phases.append(state._phase_index())
        legal = np.flatnonzero(state.legal_mask())
        state.apply(int(rng.choice(legal)))
    assert phases == [0] * 4 + [1] * 6 + [2] * 6 + [3] * 4


def test_is_legal_hero_id(hero_table: HeroTable):
    state = DraftState(hero_table=hero_table, rules_ban_count=5, fearless=True, bo=1)
    hid = int(hero_table.hero_ids[0])
    assert state.is_legal_hero_id(hid)
    assert not state.is_legal_hero_id(-1)
    state.apply_hero_id(hid)
    assert not state.is_legal_hero_id(hid)
