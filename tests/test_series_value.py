"""Series win probability: DP must match the closed form and the classic curve."""

from __future__ import annotations

import math

import pytest

from kplbp.env.series_value import (
    closed_form_constant,
    game_marginal,
    juewu_sum,
    series_win_prob,
)


@pytest.mark.parametrize("wins", [2, 3, 4])
@pytest.mark.parametrize("p", [0.35, 0.5, 0.55, 0.62, 0.8])
def test_dp_matches_closed_form(wins, p):
    n_games = 2 * wins - 1
    dp = series_win_prob([p] * n_games, wins_needed=wins)
    cf = closed_form_constant(p, wins_needed=wins)
    assert dp == pytest.approx(cf, abs=1e-12)


def test_even_series_is_fair():
    assert series_win_prob([0.5] * 7, wins_needed=4) == pytest.approx(0.5, abs=1e-12)


def test_series_amplifies_edges():
    # a 55% single-game edge is worth much more than 55% in a BO7
    p = 0.55
    series = series_win_prob([p] * 7, wins_needed=4)
    assert series > p
    assert series == pytest.approx(closed_form_constant(p, 4))
    # the amplification grows with series length
    assert series_win_prob([p] * 7, 4) > series_win_prob([p] * 5, 3) > series_win_prob([p] * 3, 2) > p


def test_score_conditioning():
    # from 3-0 up, the series can still run to game 7: 4 probabilities are needed
    p = 0.4
    expected = p + (1 - p) * (p + (1 - p) * (p + (1 - p) * p))
    assert series_win_prob([p] * 4, 4, (3, 0)) == pytest.approx(expected)
    # 3-3 in a BO7: the next game decides
    assert series_win_prob([0.7], 4, (3, 3)) == pytest.approx(0.7)
    # already decided
    assert series_win_prob([], 4, (4, 2)) == 1.0
    assert series_win_prob([], 4, (2, 4)) == 0.0


def test_series_prob_is_order_invariant():
    # With independent games the series probability is a symmetric polynomial in
    # the per-game probabilities: only the multiset matters, not the order.
    a = series_win_prob([0.9, 0.5, 0.5], 2)
    b = series_win_prob([0.5, 0.5, 0.9], 2)
    assert a == pytest.approx(b)

    c = series_win_prob([0.9, 0.9, 0.1], 2)
    d = series_win_prob([0.9, 0.1, 0.9], 2)
    assert c == pytest.approx(d)


def test_marginal_is_largest_when_the_future_is_bleak():
    # diminishing returns: a win is worth most when the remaining games are bad,
    # and almost nothing when the series is already nearly won
    weak_rest = game_marginal([0.6, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4], 4)
    strong_rest = game_marginal([0.6, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9], 4)
    assert weak_rest > strong_rest > 0


def test_juewu_sum_is_not_a_probability():
    ps = [0.55] * 7
    s = juewu_sum(ps)
    assert s == pytest.approx(3.85)
    assert s > 1.0  # cannot be a probability
    series = series_win_prob(ps, 4)
    assert 0.55 < series < 1.0
    assert not math.isclose(series, s)


def test_game_marginal_matches_dp_difference():
    ps = [0.55] * 7
    base = series_win_prob(ps, 4)
    won = series_win_prob(ps[:-1], 4, (1, 0))
    assert game_marginal(ps, 4) == pytest.approx(won - base)
    # with p=0.5 every game is worth the same 0.5 in expectation terms
    assert game_marginal([0.5] * 7, 4) == pytest.approx(
        series_win_prob([0.5] * 6, 4, (1, 0)) - 0.5)
