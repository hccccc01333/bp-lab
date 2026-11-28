"""Exact best-of-N series win probability (the correction to JueWuDraft's reward).

JueWuDraft (IEEE ToG 2021) defines the reward of a best-of-N series as

    r = sum_{i=0}^{D-1} phi(lineup_i)          (their Section III)

i.e. the *sum* of per-game win probabilities.  That is a heuristic "long-term
value", not a probability: at p=0.55 the sum over a BO7 exceeds 3, and it is
maximised by taking games that are already won.  The actual series win
probability is the probability of reaching `wins_needed` before the opponent,
which is a dynamic program over the score:

    V(a, b) = p_next * V(a+1, b) + (1 - p_next) * V(a, b+1)
    V(wins_needed, *) = 1,  V(*, wins_needed) = 0

`p_next` may differ per game (different drafts, different sides), which is
exactly the case in KPL BO7 where every game has its own draft and the seventh
is a blind pick.

For a constant p there is a closed form, used as the test oracle:

    BO(2k+1):  P = sum_{i=0}^{k-1} C(k+i, i) * p^(k+1) * (1-p)^i
"""

from __future__ import annotations

from functools import lru_cache
from math import comb


def series_win_prob(ps: list[float] | tuple[float, ...], wins_needed: int = 4,
                    score: tuple[int, int] = (0, 0)) -> float:
    """Probability that the first team wins the series, given per-game win probs.

    ``ps`` is the win probability of the remaining games in order (at least
    ``wins_needed - score[0]`` plus ``wins_needed - score[1]`` entries; extra
    entries are ignored).  ``score`` is the current (team, opponent) score.
    """
    need_a = wins_needed - score[0]
    need_b = wins_needed - score[1]
    if need_a <= 0:
        return 1.0
    if need_b <= 0:
        return 0.0
    if len(ps) < need_a + need_b - 1:
        raise ValueError(f"need at least {need_a + need_b - 1} game probabilities, got {len(ps)}")

    @lru_cache(maxsize=None)
    def value(a: int, b: int) -> float:
        if a >= need_a:
            return 1.0
        if b >= need_b:
            return 0.0
        p = float(ps[a + b])
        return p * value(a + 1, b) + (1.0 - p) * value(a, b + 1)

    return value(0, 0)


def closed_form_constant(p: float, wins_needed: int = 4) -> float:
    """Series win probability for a constant per-game probability."""
    k = wins_needed - 1
    return sum(comb(k + i, i) * (p ** wins_needed) * ((1.0 - p) ** i) for i in range(k + 1))


def juewu_sum(ps: list[float] | tuple[float, ...]) -> float:
    """JueWuDraft's long-term reward: the plain sum of per-game win rates."""
    return float(sum(ps))


def game_marginal(ps: list[float] | tuple[float, ...], wins_needed: int = 4,
                  score: tuple[int, int] = (0, 0)) -> float:
    """Value of winning the *next* game, in series-probability points."""
    base = series_win_prob(ps, wins_needed, score)
    won = series_win_prob(ps, wins_needed, (score[0] + 1, score[1]))
    return won - base
