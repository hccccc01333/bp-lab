"""Series-state DP and blind game-7 batch scorers for the unified BP benchmark.

CRITICAL HONESTY / READ THIS FIRST
----------------------------------
Both scorers below are **mechanism / condition tests only**.  The series
recursion is exact (``kplbp.env.series_value``), but every per-game win
probability is a TRANSPARENT meta-rate lineup-strength proxy
(``AlgorithmContext.proxy_game_win``), not a trained or credible win model.
The blind batch objective is a transparent, hand-weighted synergy rule, not a
value model.  Neither scorer supports a win-rate, decision-quality or
deployment claim.  Caveat on both registrations:

    MECHANISM TEST ONLY: proxy value, no credible win model

Two scorers are registered on import:

* ``series_dp_full`` -- full series DP over the *remaining* games.  The
  per-game win probabilities of future games are rebuilt from the global-BP
  used-pool state (each team consumes its highest-meta available heroes game
  by game), so the current action changes the future strength of the series.
  Control: ``series_dp_marginal`` (already registered in ``algorithms.py``).
  The two scorers share the SAME base prior, the SAME per-game proxy function,
  the SAME score definition and the SAME coefficients; the ONLY difference is
  the DP input vector: flat ``0.5`` for every future game in the marginal
  scorer versus state-dependent future probabilities here.  The unregistered
  diagnostic ``series_dp_flat_future`` switches this module back to flat
  futures and reproduces ``series_dp_marginal`` on pick decisions to machine
  precision -- this is the controlled-comparison check.

* ``blind_g7_batch`` -- on game-7 blind-pick tasks (``BlindPickState``), fill
  the five simultaneous slots as a BATCH: a small deterministic beam search
  maximises a transparent lineup-synergy proxy (meta power + role coverage +
  pairwise role-diverse power).  The resulting batch tilts the distribution
  over the current legal heroes while keeping full legal support.  On any
  non-blind task it returns the legal meta prior through ``legal_probs`` and
  sets an explicit ``task.meta`` flag.

The benchmark runner does not import this module (existing files are read-only
for this task).  Import it explicitly before building the registry::

    import kplbp.bench.algo_series_dp  # noqa: F401  -- registers two scorers

No file outside this module and ``docs/bench_p3_series_dp.md`` is modified.
No scientific conclusion may be drawn from synthetic tasks
(``build_synthetic_tasks`` says the same).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from kplbp.bench.algorithms import AlgorithmContext, legal_probs, register
from kplbp.bench.tasks import DecisionTask
from kplbp.env.blind import BlindPickState
from kplbp.env.series_value import game_marginal, series_win_prob

__all__ = ["series_dp_full", "blind_g7_batch"]

# Coefficients are IDENTICAL to series_dp_marginal so the controlled comparison
# isolates the recursion, not the weighting.
_PICK_GAIN = 6.0
_BAN_GAIN = 4.0

# Blind batch hyper-parameters (rule-based, auditable, CPU-cheap).
_BEAM_WIDTH = 4
_BATCH_BOOST = 2.5
_NEXT_BOOST = 1.5
_SYN_W_META = 0.55
_SYN_W_ROLES = 0.25
_SYN_W_PAIR = 0.20

_CAVEAT = (
    "MECHANISM TEST ONLY: proxy value, no credible win model. The series recursion "
    "(series_value.py) is exact but each per-game p is AlgorithmContext.proxy_game_win, a "
    "transparent meta-rate lineup-strength rule; the blind batch objective is a hand-weighted "
    "synergy rule of the same kind (cf. search/proxy_value.py V_SEARCH/V_AUDIT, whose credibility "
    "gate failed). Agreement with the reconstructed coach is imitation, not win quality."
)

# Signature shared by the two future-probability builders.  ``remove_own`` /
# ``remove_opp`` are hero ids made unavailable by the candidate action.
FutureBuilder = Callable[
    [AlgorithmContext, "_SeriesView", int | None, int | None, int], list[float]
]


# ---------------------------------------------------------------------------
# series-state helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _FutureBase:
    """Candidate-independent future lineups and the hero prefix they consume."""

    own_lineups: tuple[tuple[int, ...], ...]
    opp_lineups: tuple[tuple[int, ...], ...]
    own_prefix: frozenset[int]
    opp_prefix: frozenset[int]


@dataclass(frozen=True, eq=False)
class _SeriesView:
    """Per-task immutable view of the series state used by the DP recursion."""

    side: str
    score: tuple[int, int]
    score_diff_blue: float
    wins_needed: int
    n_ps: int
    own_sorted: tuple[int, ...]
    opp_sorted: tuple[int, ...]
    own_extra: frozenset[int]
    opp_extra: frozenset[int]
    meta_list: list[float]
    pos: dict[int, int]
    base: _FutureBase


def _fast_win(
    meta: Sequence[float], pos: dict[int, int], own: Sequence[int], opp: Sequence[int],
    side: str, score_diff_blue: float,
) -> float:
    """Algebraically identical to ``AlgorithmContext.proxy_game_win``.

    ``proxy_game_win`` rebuilds the hero-index dict, the meta array and calls
    ``np.mean`` on tiny lists on EVERY call; the DP needs hundreds of calls per
    decision.  Precomputing the lookup and using an order-preserving Python
    sum removes that overhead.  The formula is copied verbatim, so the value
    INPUT is unchanged relative to ``series_dp_marginal`` (verified to machine
    precision in ``docs/bench_p3_series_dp.md``).
    """

    def strength(heroes: Sequence[int]) -> float:
        vals = [meta[pos[int(h)]] for h in heroes if int(h) in pos]
        return sum(vals) / len(vals) if vals else 0.35

    blue, red = (own, opp) if side == "blue" else (opp, own)
    diff = 3.0 * (strength(blue) - strength(red)) + 0.08 * score_diff_blue
    return float(1.0 / (1.0 + math.exp(-diff)))


def _take_top(
    ordered: Sequence[int], consumed: set[int], pointer: int, k: int
) -> tuple[list[int], int]:
    """First ``k`` heroes in ``ordered`` not in ``consumed``, advancing ``pointer`` once.

    Keeping a monotone pointer makes the whole future-probability construction
    O(H) per team per candidate rather than O(k * H).
    """
    out: list[int] = []
    while pointer < len(ordered) and len(out) < k:
        hid = int(ordered[pointer])
        pointer += 1
        if hid not in consumed:
            out.append(hid)
    return out, pointer


def _future_lineups(
    ordered: Sequence[int], extra: frozenset[int], remove: int | None, n_future: int
) -> tuple[tuple[tuple[int, ...], ...], frozenset[int]]:
    """Baseline lineups for each future game and the hero prefix they consume."""
    consumed = set(extra)
    if remove is not None:
        consumed.add(int(remove))
    pointer = 0
    lineups: list[tuple[int, ...]] = []
    for _ in range(max(0, int(n_future))):
        lineup, pointer = _take_top(ordered, consumed, pointer, 5)
        lineups.append(tuple(lineup))
    prefix = frozenset(h for lineup in lineups for h in lineup)
    return tuple(lineups), prefix


def _series_view(task: DecisionTask, ctx: AlgorithmContext) -> _SeriesView:
    """Build the series view; used pools follow the global-BP (fearless) rule.

    ``DraftState.used(side)`` already contains every hero the side has picked
    in the series so far, including the current game -- exactly the global-BP
    pool that must be excluded from future lineups.  With ``fearless=False``
    (or a blind state, which has no ``used`` method) the pools are empty.
    """
    state = task.state
    opp_side = "red" if task.side == "blue" else "blue"
    meta = np.asarray(ctx.table.meta_pick_rate, dtype=np.float64)
    order = np.argsort(-meta, kind="stable")
    ordered = tuple(int(ctx.hero_ids[i]) for i in order)

    own_extra: set[int] = set()
    opp_extra: set[int] = set()
    used_fn = getattr(state, "used", None)
    fearless = bool(getattr(state, "fearless", False))
    if used_fn is not None and fearless:
        own_extra = {int(h) for h in used_fn(task.side)}
        opp_extra = {int(h) for h in used_fn(opp_side)}

    wins_needed = max(2, int(task.bo) // 2 + 1)
    s_blue = int(getattr(state, "series_score_blue", 0) or 0)
    s_red = int(getattr(state, "series_score_red", 0) or 0)
    n_ps = max(1, (wins_needed - s_blue) + (wins_needed - s_red) - 1)
    n_future = n_ps - 1
    own_lineups, own_prefix = _future_lineups(ordered, frozenset(own_extra), None, n_future)
    opp_lineups, opp_prefix = _future_lineups(ordered, frozenset(opp_extra), None, n_future)
    return _SeriesView(
        side=task.side,
        score=(s_blue, s_red),
        score_diff_blue=float(s_blue - s_red),
        wins_needed=wins_needed,
        n_ps=n_ps,
        own_sorted=ordered,
        opp_sorted=ordered,
        own_extra=frozenset(own_extra),
        opp_extra=frozenset(opp_extra),
        meta_list=[float(x) for x in meta],
        pos={int(h): i for i, h in enumerate(ctx.hero_ids)},
        base=_FutureBase(own_lineups, opp_lineups, own_prefix, opp_prefix),
    )


def _state_future_ps(
    ctx: AlgorithmContext,
    view: _SeriesView,
    remove_own: int | None,
    remove_opp: int | None,
    n_future: int,
) -> list[float]:
    """Future per-game win probabilities from the global-BP used-pool state.

    At every future game each team takes its five highest-meta *available*
    heroes, where "available" excludes the series-wide used pool plus heroes
    consumed by earlier modelled future games (and plus the candidate action's
    hero when applicable).  ``_fast_win`` -- algebraically identical to
    ``ctx.proxy_game_win``, the same transparent value input used by
    ``series_dp_marginal`` -- turns the two lineups into a per-game blue-win
    probability.  Side assignment and score diff are held at their current
    values (documented simplification).
    """
    own_lineups = view.base.own_lineups
    opp_lineups = view.base.opp_lineups
    # Removing a candidate only changes future lineups if that hero lies in the
    # top-5-per-game prefix the baseline actually consumes.  Most candidates do
    # not, so they reuse the baseline and no top-k scan is needed.
    if remove_own is not None and int(remove_own) in view.base.own_prefix:
        own_lineups, _ = _future_lineups(
            view.own_sorted, view.own_extra, int(remove_own), n_future
        )
    if remove_opp is not None and int(remove_opp) in view.base.opp_prefix:
        opp_lineups, _ = _future_lineups(
            view.opp_sorted, view.opp_extra, int(remove_opp), n_future
        )
    return [
        _fast_win(view.meta_list, view.pos, own5, opp5, view.side, view.score_diff_blue)
        for own5, opp5 in zip(own_lineups, opp_lineups)
    ]


def _flat_future_ps(
    ctx: AlgorithmContext,
    view: _SeriesView,
    remove_own: int | None,
    remove_opp: int | None,
    n_future: int,
) -> list[float]:
    """Diagnostic control: flat 0.5 for every future game (series_dp_marginal)."""
    del ctx, view, remove_own, remove_opp
    return [0.5] * max(0, int(n_future))


def _series_scores(
    task: DecisionTask, ctx: AlgorithmContext, future_fn: FutureBuilder,
    view: _SeriesView | None = None,
) -> np.ndarray:
    """Candidate scores.  Only ``future_fn`` changes between full and control."""
    base = np.asarray(
        ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate,
        dtype=np.float64,
    )
    scores = base + 1e-3  # identical base to series_dp_marginal
    state = task.state
    opp_side = "red" if task.side == "blue" else "blue"
    own = [int(h) for h in state.picks(task.side)]
    opp = [int(h) for h in state.picks(opp_side)]
    view = view if view is not None else _series_view(task, ctx)
    n_future = view.n_ps - 1
    # Candidate-independent future p: compute once, reuse for the many heroes
    # that are not in the consumed top-5 prefix (the common case).
    base_ps = future_fn(ctx, view, None, None, n_future)

    for i in np.flatnonzero(task.legal_mask):
        hid = int(ctx.hero_ids[i])
        if task.phase == "pick":
            # Immediate game: EXACTLY the same p_next as series_dp_marginal.
            p_now = _fast_win(view.meta_list, view.pos, own + [hid], opp,
                              view.side, view.score_diff_blue)
            future_ps = (
                future_fn(ctx, view, hid, None, n_future)
                if hid in view.base.own_prefix else base_ps
            )
            ps = [p_now] + future_ps
            marginal = game_marginal(ps, view.wins_needed, view.score)
            scores[i] += _PICK_GAIN * float(marginal)
        else:
            # Denial: the opponent "with" the hero vs "without" it, propagated
            # through the same DP recursion (series_dp_marginal uses raw p here).
            p_with = _fast_win(view.meta_list, view.pos, own, opp + [hid],
                               view.side, view.score_diff_blue)
            p_without = _fast_win(view.meta_list, view.pos, own, opp,
                                  view.side, view.score_diff_blue)
            ps_with = [p_with] + base_ps
            ps_without = [p_without] + (
                future_fn(ctx, view, None, hid, n_future)
                if hid in view.base.opp_prefix else base_ps
            )
            v_with = series_win_prob(ps_with, view.wins_needed, view.score)
            v_without = series_win_prob(ps_without, view.wins_needed, view.score)
            scores[i] += _BAN_GAIN * max(0.0, v_without - v_with)
    return scores


@register(
    "series_dp_full",
    description=(
        "Full series DP over remaining games; future per-game p rebuilt from the "
        "global-BP used-pool state (transparent meta-rate proxy input)"
    ),
    surrogate=True,
    reused_asset=(
        "src/kplbp/env/series_value.py :: series_win_prob / game_marginal + "
        "src/kplbp/bench/algorithms.py :: proxy_game_win (untrained proxy)"
    ),
    caveats=_CAVEAT,
)
def series_dp_full(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    """Series-state-aware version of ``series_dp_marginal``.

    Controlled comparison: same base, same proxy, same marginal definition,
    same coefficients -- only the future-game probability vector differs
    (state-dependent recursion here, flat 0.5 in ``series_dp_marginal``).
    """
    view = _series_view(task, ctx)
    scores = _series_scores(task, ctx, _state_future_ps, view)
    task.meta["series_dp_full_mode"] = "state_recursion"
    task.meta["series_dp_full_n_future_games"] = int(view.n_ps - 1)
    return legal_probs(scores, task.legal_mask)


def series_dp_flat_future(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    """UNREGISTERED diagnostic: swap the state recursion for flat 0.5 futures.

    On *pick* decisions this reproduces ``series_dp_marginal`` to machine
    precision, which is the proof that the registered scorer's only difference
    is the DP input vector.  On *ban* decisions ``series_dp_marginal`` uses a
    raw p difference rather than a series-probability difference, so the two
    are intentionally not identical there.
    """
    scores = _series_scores(task, ctx, _flat_future_ps)
    return legal_probs(scores, task.legal_mask)


# ---------------------------------------------------------------------------
# blind game-7 batch helpers
# ---------------------------------------------------------------------------


def _is_blind(task: DecisionTask) -> bool:
    """True for a blind game-7 task (state type or explicit task flag)."""
    return isinstance(task.state, BlindPickState) or bool(task.meta.get("blind", False))


class _SynergyEvaluator:
    """Precomputed transparent lineup-synergy proxy, in [0, 1].

        S(L) = 0.55 * mean(meta_i)
             + 0.25 * (#distinct roles / |L|)
             + 0.20 * mean_{i<j} 1[role_i != role_j] * sqrt(meta_i * meta_j)

    Rule-based and hand-weighted (same family as V_SEARCH, but self-contained
    so synthetic tables work and no asset load enters the timed path).  It is
    NOT a win model; see the module caveat.  Per-hero arrays are built once per
    decision, and :meth:`expand` updates the score in O(1) per beam expansion.
    """

    def __init__(self, ctx: AlgorithmContext) -> None:
        meta = np.asarray(ctx.table.meta_pick_rate, dtype=np.float64)
        self.meta = [float(np.clip(x, 0.0, 1.0)) for x in meta]
        roles = np.asarray(ctx.table.role_onehot)
        self.role_idx = [int(x) for x in np.argmax(roles, axis=1)]
        self.sqrt_meta = [math.sqrt(x) for x in self.meta]
        self.pos = {int(h): i for i, h in enumerate(ctx.hero_ids)}

    def state(self, lineup: Sequence[int]):
        """Build a beam state from a (possibly partial) lineup of hero IDs."""
        st = _BeamState()
        for h in lineup:
            st = self.expand(st, int(h))
        return st

    def expand(self, st, hid: int):
        """Add hero ID ``hid``; update all sufficient statistics in O(1).

        ``ids`` always stores hero IDs (never table indices) so the returned
        batch maps straight back to the action space.
        """
        j = self.pos.get(int(hid))
        if j is None:
            return st
        n = st.n
        m = self.meta[j]
        sm = self.sqrt_meta[j]
        r = self.role_idx[j]
        new_s_meta = st.s_meta + m
        new_sqrt_total = st.sqrt_total + sm
        new_sqrt_by_role = dict(st.sqrt_by_role)
        same_role_sum = new_sqrt_by_role.get(r, 0.0)
        delta_pair = sm * (st.sqrt_total - same_role_sum)
        new_sqrt_by_role[r] = same_role_sum + sm
        new_counts = dict(st.role_counts)
        new_counts[r] = new_counts.get(r, 0) + 1
        new_pair_sum = st.pair_sum + delta_pair
        new_pair_n = n * (n + 1) // 2
        size = n + 1
        meta_term = new_s_meta / size
        role_term = len(new_counts) / size
        pair_term = new_pair_sum / new_pair_n if new_pair_n else 0.0
        score = (
            _SYN_W_META * meta_term
            + _SYN_W_ROLES * role_term
            + _SYN_W_PAIR * pair_term
        )
        return _BeamState(
            ids=st.ids + (int(hid),), score=score, n=size, s_meta=new_s_meta,
            sqrt_total=new_sqrt_total, sqrt_by_role=new_sqrt_by_role,
            role_counts=new_counts, pair_sum=new_pair_sum,
        )


class _BeamState:
    """Sufficient statistics of a partial lineup for incremental synergy.

    A slotted plain class (rather than a frozen dataclass) because the beam
    creates thousands of these per decision and the generated dataclass
    ``__init__`` was the measured hot spot.
    """

    __slots__ = (
        "ids", "score", "n", "s_meta", "sqrt_total",
        "sqrt_by_role", "role_counts", "pair_sum",
    )

    def __init__(
        self,
        ids: tuple[int, ...] = (),
        score: float = 0.0,
        n: int = 0,
        s_meta: float = 0.0,
        sqrt_total: float = 0.0,
        sqrt_by_role: dict[int, float] | None = None,
        role_counts: dict[int, int] | None = None,
        pair_sum: float = 0.0,
    ) -> None:
        self.ids = ids
        self.score = score
        self.n = n
        self.s_meta = s_meta
        self.sqrt_total = sqrt_total
        self.sqrt_by_role = {} if sqrt_by_role is None else sqrt_by_role
        self.role_counts = {} if role_counts is None else role_counts
        self.pair_sum = pair_sum


def _beam_batch(
    own: Sequence[int], legal_ids: Sequence[int], remaining: int, ctx: AlgorithmContext
) -> tuple[list[int], float]:
    """Deterministically fill ``remaining`` slots into a high-synergy batch.

    Beam search of width 4 keeps this a genuine set-level (batch) optimisation
    rather than a myopic one-step greedy: each partial lineup is expanded by
    every legal hero, scored incrementally by :func:`_SynergyEvaluator.expand`,
    and only the best four survive to the next slot.  Ties are broken by the
    lineup tuple, so the result is fully deterministic and independent of hero
    order in the legal set.
    """
    synergy = _SynergyEvaluator(ctx)
    if remaining <= 0:
        st = synergy.state(own)
        return [int(h) for h in own], float(st.score)
    beam = [synergy.state(own)]
    for _ in range(int(remaining)):
        candidates = []
        for st in beam:
            have = set(st.ids)
            for hid in legal_ids:
                if int(hid) in have:
                    continue
                candidates.append(synergy.expand(st, int(hid)))
        if not candidates:
            break
        candidates.sort(key=lambda st: (-st.score, st.ids))
        beam = candidates[:_BEAM_WIDTH]
    top = beam[0]
    return [int(h) for h in top.ids], float(top.score)


@register(
    "blind_g7_batch",
    description=(
        "Game-7 blind pick: deterministic beam batch fill under a transparent "
        "lineup-synergy proxy; non-blind tasks fall back to the legal meta prior"
    ),
    surrogate=True,
    reused_asset="none (self-contained rule-based synergy; cf. search/proxy_value.py V_SEARCH)",
    caveats=_CAVEAT,
)
def blind_g7_batch(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    """Batch-optimise the simultaneous G7 picks, or fall back to the prior.

    Blind: beam-optimise the acting side's five-hero batch from the CURRENT
    partial lineup and the legal pool, then tilt the current decision toward
    that batch (extra tilt on the next slot).  Full legal support is kept via
    ``legal_probs``.  Non-blind: plain legal meta prior and a clear meta flag.
    """
    mask = np.asarray(task.legal_mask, dtype=bool)
    base = np.asarray(
        ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate,
        dtype=np.float64,
    )
    prior_scores = base + 1e-3

    if not _is_blind(task):
        task.meta["blind_g7_batch_applied"] = False
        task.meta["blind_g7_batch_mode"] = "non_blind_prior_fallback"
        task.meta["blind_g7_batch_reason"] = "state is not BlindPickState and meta.blind is not set"
        return legal_probs(prior_scores, mask)

    own = [int(h) for h in task.state.picks(task.side)]
    legal_ids = tuple(int(ctx.hero_ids[i]) for i in np.flatnonzero(mask))
    remaining = max(0, 5 - len(own))
    batch, batch_score = _beam_batch(own, legal_ids, remaining, ctx)

    scores = np.log(np.maximum(prior_scores, 1e-12))
    pos = {int(h): i for i, h in enumerate(ctx.hero_ids)}
    for hid in batch:
        j = pos.get(int(hid))
        if j is not None and mask[j]:
            scores[j] += _BATCH_BOOST
    if remaining > 0 and len(batch) > len(own):
        j = pos.get(int(batch[len(own)]))
        if j is not None and mask[j]:
            scores[j] += _NEXT_BOOST

    task.meta["blind_g7_batch_applied"] = True
    task.meta["blind_g7_batch_mode"] = "batch_synergy"
    task.meta["blind_g7_batch_lineup"] = [int(h) for h in batch]
    task.meta["blind_g7_batch_synergy"] = float(batch_score)
    task.meta["blind_g7_batch_remaining_slots"] = int(remaining)
    return legal_probs(scores, mask)
