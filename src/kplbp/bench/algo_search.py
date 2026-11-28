"""Low-budget search *mechanisms* for the unified KPL BP benchmark.

CRITICAL HONESTY / READ THIS FIRST
----------------------------------
Everything in this module is a **mechanism / condition test only**, never a
win-rate, strength or deployment claim.  The leaf evaluator is
:class:`kplbp.search.proxy_value.ProxyValue`, whose own header records that the
value-credibility gate FAILED.  Its two weight sets are deliberately different:
``V_SEARCH`` drives the search and ``V_AUDIT`` judges the resulting leaf, so the
search does not grade its own homework.  Neither is a trained value model.  A
distribution produced here measures *whether a search mechanism runs and how
it changes a distribution under a proxy objective* -- nothing about which
side wins a real series.  Use the same-sim-budget greedy diagnostic
(:func:`greedy_same_budget`) as the reference point, never a zero-sim baseline.

Three scorers are registered on import:

* ``pimc_determinization`` -- determinization (sample opponent hidden system /
  intended hand from a logged-data prior, solve each sampled game by a shallow
  perfect-information proxy lookahead, vote over samples).  STRATEGY FUSION
  caveat: determinization assumes the opponent's hidden plan is independent of
  our actions; an adapting opponent breaks that assumption and the vote can be
  systematically wrong even with infinite samples (Ginsberg 2001; Lisy 2014).
* ``gumbel_mcts_lite`` -- Gumbel perturbation + sequential halving at the node
  (depth-1 tree, root only), small pure-numpy implementation, NOT JAX mctx.
  Guarantees require accurate Q and full prior support; the proxy leaf value is
  neither, so the guarantee does not transfer.
* ``one_step_rosmo`` -- regularized one-step offline policy improvement over a
  logged frequency/meta behaviour policy (ROSMO-style alternative to full
  MuZero-Unplugged search, arXiv:2210.05980).  The "advantage" is a single
  proxy-score difference, not a credible Q.

Sim budget helper
-----------------
``ctx.search_sim_budget`` (if set) > env var ``KPLBP_SEARCH_SIMS`` > 32.
Requested values snap to the nearest supported budget in {8, 32, 128} to keep
runtime bounded; the request and effective value are recorded in ``task.meta``.

The benchmark runner does not import this module (existing files are read-only
for this task).  Import it explicitly before building the registry::

    import kplbp.bench.algo_search  # noqa: F401  -- registers the three scorers

No file outside this module is modified.  No scientific conclusion may be drawn
from synthetic tasks (``build_synthetic_tasks`` says the same).
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Sequence

import numpy as np

from kplbp.bench.algorithms import AlgorithmContext, legal_probs, register
from kplbp.bench.tasks import DecisionTask
from kplbp.env.blind import BlindPickState
from kplbp.search.proxy_value import ProxyValue, V_AUDIT, V_SEARCH

__all__ = [
    "pimc_determinization",
    "gumbel_mcts_lite",
    "one_step_rosmo",
    "greedy_same_budget",
]

# Supported sim budgets and their default.  Kept small on purpose: 4c CPU, <2s
# per decision typical after the one-time ProxyValue asset load.
SUPPORTED_SIMS: tuple[int, ...] = (8, 32, 128)
DEFAULT_SIMS = 32
SIM_ENV_VAR = "KPLBP_SEARCH_SIMS"
SIM_CTX_ATTR = "search_sim_budget"
MAX_ROOT_CANDIDATES = 16
MAX_LINEUP = 5
_HIDDEN_SAMPLE_SIZE = 8  # extra tail so removing our action still leaves five

_PIMC_CAVEAT = (
    "MECHANISM/CONDITION TEST ONLY -- NOT a win-rate or strength claim. ProxyValue failed its "
    "credibility gate (reports/value_credibility_a.md); V_SEARCH drives the shallow lookahead and "
    "V_AUDIT independently judges leaves. STRATEGY FUSION: sampled hidden opponent hands are "
    "treated as fixed while our action is chosen; an opponent that adapts to our pick breaks the "
    "determinization assumption. Vote quality also depends on an uncalibrated logged prior."
)
_GUMBEL_CAVEAT = (
    "MECHANISM/CONDITION TEST ONLY -- NOT a win-rate or strength claim. Pure-numpy depth-1 "
    "Gumbel + sequential halving (not JAX mctx). The policy-improvement guarantee requires "
    "accurate Q and full prior support; the ProxyValue leaf (V_SEARCH) and frequency prior "
    "satisfy neither, and the final leaf is judged with V_AUDIT. Low sim budgets make halving "
    "noise-dominated by design."
)
_ROSMO_CAVEAT = (
    "MECHANISM/CONDITION TEST ONLY -- NOT a win-rate or strength claim. One-step exponential "
    "tilt of the logged behaviour prior by a single ProxyValue (V_AUDIT) advantage with reverse-KL "
    "regularization. No learned Q, no multi-step rollout: the 5.6%-wall-clock/+43% figure from "
    "arXiv:2210.05980 is a result in Atari, NOT evidence for this proxy or for KPL BP."
)

_PROXY_SINGLETON: ProxyValue | None = None
_PROXY_LOAD_ATTEMPTED = False


def _get_proxy() -> ProxyValue | None:
    """Lazily build one shared ProxyValue; never fail a scorer if assets move.

    One-time asset load (~1-2s here) is outside the per-decision timing path.
    Without assets, scorers degrade to the behaviour prior and record that in
    ``task.meta``; this is still a legal, normalized distribution.
    """
    global _PROXY_SINGLETON, _PROXY_LOAD_ATTEMPTED
    if not _PROXY_LOAD_ATTEMPTED:
        _PROXY_LOAD_ATTEMPTED = True
        try:
            _PROXY_SINGLETON = ProxyValue()
        except Exception:  # pragma: no cover - defensive asset fallback
            _PROXY_SINGLETON = None
    return _PROXY_SINGLETON


def _sim_budget(task: DecisionTask, ctx: AlgorithmContext) -> int:
    """Resolve sim budget from ctx attribute, env var, then default 32."""
    raw = getattr(ctx, SIM_CTX_ATTR, None)
    source = f"ctx.{SIM_CTX_ATTR}"
    if raw is None:
        raw = os.environ.get(SIM_ENV_VAR)
        source = SIM_ENV_VAR
    if raw is None:
        requested = DEFAULT_SIMS
        source = "default"
    else:
        try:
            requested = int(raw)
        except (TypeError, ValueError):
            requested = DEFAULT_SIMS
            source = f"invalid:{source}->default"
    effective = min(SUPPORTED_SIMS, key=lambda s: (abs(s - requested), s))
    task.meta["p1_search_sim_requested"] = int(requested)
    task.meta["p1_search_sim_source"] = source
    task.meta["p1_search_sims"] = int(effective)
    return effective


def _rng(task: DecisionTask, salt: str) -> np.random.Generator:
    """Deterministic per-decision RNG (never uses the coach label)."""
    digest = hashlib.sha256(f"{task.decision_id}|{salt}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _policy_prior(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    """Behaviour prior from strictly-past logged frequency + hero-table meta.

    Zeros on illegal actions.  ``window_counts`` excludes same-day games, so
    no label leakage enters the prior.
    """
    mask = np.asarray(task.legal_mask, dtype=bool)
    counts = ctx.window_counts(task.as_of_date, task.phase)
    base = np.asarray(
        ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate,
        dtype=np.float64,
    )
    weight = np.sqrt(np.maximum(counts, 0.0) + 1.0) * (0.05 + np.clip(base, 0.0, None))
    weight = np.where(mask, np.nan_to_num(weight, nan=0.0), 0.0)
    total = float(weight.sum())
    if not math.isfinite(total) or total <= 0.0:
        weight = mask.astype(np.float64)
        total = float(weight.sum())
    return weight / total if total > 0 else weight


def _public_picks(task: DecisionTask) -> tuple[list[int], list[int]]:
    """Own picks and *public* opponent picks (hidden under blind/hidden modes)."""
    side = task.side
    opp = "red" if side == "blue" else "blue"
    own = [int(h) for h in task.state.picks(side)]
    hidden = isinstance(task.state, BlindPickState) or task.spec.info_mode != "full"
    opp_picks: list[int] = [] if hidden else [int(h) for h in task.state.picks(opp)]
    return own, opp_picks


def _sample_hidden_hands(
    task: DecisionTask,
    ctx: AlgorithmContext,
    prior: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    own: Sequence[int],
    opp_public: Sequence[int],
) -> list[list[int]]:
    """Sample opponent hidden systems/hands from the logged-data prior.

    Each sample is an ordered list of hero ids: observed opponent picks first,
    then heroes drawn without replacement from ``prior`` (frequency + meta),
    with a tail so removing the candidate hero still leaves five heroes.
    """
    legal = np.flatnonzero(task.legal_mask)
    weights = prior[legal].copy()
    total = float(weights.sum())
    if total <= 0 or not math.isfinite(total):
        weights = np.ones(len(legal), dtype=np.float64) / max(1, len(legal))
    else:
        weights /= total
    hero_ids = np.asarray(ctx.hero_ids, dtype=np.int64)
    forced = [int(h) for h in opp_public]
    samples: list[list[int]] = []
    for _ in range(max(1, int(n_samples))):
        size = min(len(legal), max(_HIDDEN_SAMPLE_SIZE, len(forced) + MAX_LINEUP))
        drawn = rng.choice(legal, size=size, replace=False, p=weights)
        hidden: list[int] = []
        for h in forced:
            if h not in hidden and h not in own:
                hidden.append(int(h))
        for j in drawn:
            hid = int(hero_ids[j])
            if hid not in hidden and hid not in own and len(hidden) < size:
                hidden.append(hid)
        samples.append(hidden)
    return samples


def _candidates(prior: np.ndarray, max_k: int = MAX_ROOT_CANDIDATES) -> np.ndarray:
    """Top-K legal hero indices by behaviour prior (full support kept in prior)."""
    legal = np.flatnonzero(prior > 0)
    k = min(max_k, len(legal))
    if k == 0:
        return legal
    return legal[np.argsort(-prior[legal], kind="stable")[:k]]


def _leaf_value(
    pv: ProxyValue | None,
    task: DecisionTask,
    ctx: AlgorithmContext,
    hero_index: int,
    hidden: Sequence[int],
    own: Sequence[int],
    prior_order: np.ndarray,
    weights: dict[str, float],
    rng: np.random.Generator | None = None,
) -> float:
    """Shallow perfect-information leaf: greedy prior fill + proxy score.

    Pick: own lineup is current own picks + candidate, greedily filled to five
    by the logged prior; the opponent leaf is the sampled hidden hand with the
    candidate removed.  Ban: own lineup is filled from current picks; the
    opponent leaf loses the banned hero (denial).  This is NOT minimax: the
    continuation is greedy and the opponent does not adapt (strategy fusion).
    """
    if pv is None:
        return 0.0
    hero_ids = np.asarray(ctx.hero_ids, dtype=np.int64)
    hid = int(hero_ids[hero_index])
    opp_leaf = [int(h) for h in hidden if int(h) != hid][:MAX_LINEUP]
    own_leaf = [int(h) for h in own if int(h) != hid]
    if task.phase == "pick":
        own_leaf.append(hid)
    for j in prior_order:
        if len(own_leaf) >= MAX_LINEUP:
            break
        hj = int(hero_ids[j])
        if hj not in own_leaf:
            own_leaf.append(hj)
    return float(
        pv.score(own_leaf, opp_leaf, task.as_of_date, weights, perturb=rng)
    )


def _finalize(task: DecisionTask, scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Guarantee the registry contract: finite, zero illegal, positive legal."""
    clean = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0,
                          posinf=1e6, neginf=-1e6)
    out = legal_probs(clean, mask)
    task.meta["p1_search_proxy"] = "loaded" if _PROXY_SINGLETON is not None else "unavailable_fallback"
    return out


@register(
    "pimc_determinization",
    description=(
        "PIMC: sample logged opponent hidden hands, shallow perfect-information proxy "
        "lookahead per sample, audit-judged vote over samples"
    ),
    surrogate=True,
    reused_asset="src/kplbp/search/proxy_value.py :: ProxyValue (V_SEARCH solve / V_AUDIT judge)",
    caveats=_PIMC_CAVEAT,
)
def pimc_determinization(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    """Determinization + vote.  Sim budget 8/32/128 (default 32)."""
    sims = _sim_budget(task, ctx)
    mask = np.asarray(task.legal_mask, dtype=bool)
    prior = _policy_prior(task, ctx)
    pv = _get_proxy()
    rng = _rng(task, "pimc")
    own, opp_public = _public_picks(task)
    samples = _sample_hidden_hands(task, ctx, prior, sims, rng, own, opp_public)
    cands = _candidates(prior)
    prior_order = np.argsort(-prior, kind="stable")
    n = ctx.n_heroes
    votes = np.zeros(n, dtype=np.float64)

    for hidden in samples:
        # V_SEARCH solves the determinized (perfect-information) subproblem.
        search_vals = np.array([
            _leaf_value(pv, task, ctx, int(j), hidden, own, prior_order, V_SEARCH)
            for j in cands
        ], dtype=np.float64)
        winner = int(cands[int(np.argmax(search_vals))])
        # V_AUDIT judges the winning leaf independently; it only modulates the
        # vote weight, so the solver never grades its own homework.
        audit = _leaf_value(pv, task, ctx, winner, hidden, own, prior_order, V_AUDIT)
        votes[winner] += 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, audit))))

    task.meta["p1_search_candidates"] = int(len(cands))
    task.meta["p1_search_determinizations"] = int(len(samples))
    scores = votes + 1e-3 * np.log(np.maximum(prior, 1e-12))
    return _finalize(task, scores, mask)


@register(
    "gumbel_mcts_lite",
    description=(
        "Depth-1 pure-numpy Gumbel perturbation + sequential halving over top-K "
        "legal actions; ProxyValue V_SEARCH leaf, V_AUDIT final judge"
    ),
    surrogate=True,
    reused_asset="src/kplbp/search/proxy_value.py :: ProxyValue (V_SEARCH leaf / V_AUDIT judge)",
    caveats=_GUMBEL_CAVEAT,
)
def gumbel_mcts_lite(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    """Gumbel + sequential halving at the root.  Sim budget 8/32/128 (default 32)."""
    sims = _sim_budget(task, ctx)
    mask = np.asarray(task.legal_mask, dtype=bool)
    prior = _policy_prior(task, ctx)
    pv = _get_proxy()
    rng = _rng(task, "gumbel")
    own, opp_public = _public_picks(task)
    hidden = _sample_hidden_hands(task, ctx, prior, 1, rng, own, opp_public)[0]
    cands = _candidates(prior)
    prior_order = np.argsort(-prior, kind="stable")
    log_prior = np.log(np.maximum(prior, 1e-12))

    # Sequential halving at the node: halve the active set each round, spend a
    # constant number of simulations per surviving action per round.
    active = [int(j) for j in cands]
    rounds = max(1, int(math.ceil(math.log2(max(2, len(active))))))
    q_sum: dict[int, float] = {j: 0.0 for j in active}
    q_n: dict[int, int] = {j: 0 for j in active}
    for r in range(rounds):
        m = max(1, int(round(sims / (rounds * max(1, len(active))))))
        for j in active:
            for _ in range(m):
                # Per-simulation perturbed proxy weight draw = sampled Q noise.
                q_sum[j] += _leaf_value(pv, task, ctx, j, hidden, own, prior_order,
                                        V_SEARCH, rng=rng)
                q_n[j] += 1
        rank = np.array([
            q_sum[j] / max(1, q_n[j]) + log_prior[j] + float(rng.gumbel())
            for j in active
        ])
        if r < rounds - 1:
            keep = max(2, len(active) // 2)
            active = [active[i] for i in np.argsort(-rank)[:keep]]

    scores = log_prior.copy()
    for j in active:
        # Independent audit leaf judgment for the surviving actions.
        scores[j] += 3.0 * _leaf_value(pv, task, ctx, j, hidden, own, prior_order, V_AUDIT)
    task.meta["p1_search_candidates"] = int(len(cands))
    task.meta["p1_search_survivors"] = int(len(active))
    task.meta["p1_search_halving_rounds"] = int(rounds)
    return _finalize(task, scores, mask)


@register(
    "one_step_rosmo",
    description=(
        "ROSMO-style regularized one-step offline improvement over the logged "
        "frequency/meta behaviour policy (no tree search, CPU-cheap)"
    ),
    surrogate=True,
    reused_asset="src/kplbp/search/proxy_value.py :: ProxyValue (V_AUDIT advantage)",
    caveats=_ROSMO_CAVEAT,
)
def one_step_rosmo(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    """One-step exponential tilt: pi(a) ~ pi_b(a) * exp(A_a / lambda).

    This is the closed form of ``max_pi <pi, A> - lambda * KL(pi || pi_b)``,
    i.e. regularized one-step policy improvement with a behaviour anchor
    (the ROSMO-style cheap alternative to full offline MCTS, arXiv:2210.05980).
    No sim budget is consumed; one proxy evaluation per legal action.
    """
    mask = np.asarray(task.legal_mask, dtype=bool)
    prior = _policy_prior(task, ctx)
    pv = _get_proxy()
    rng = _rng(task, "rosmo")
    own, opp_public = _public_picks(task)
    hidden = _sample_hidden_hands(task, ctx, prior, 1, rng, own, opp_public)[0]
    prior_order = np.argsort(-prior, kind="stable")

    advantages = np.zeros(ctx.n_heroes, dtype=np.float64)
    legal = np.flatnonzero(mask)
    for j in legal:
        advantages[j] = _leaf_value(pv, task, ctx, int(j), hidden, own, prior_order, V_AUDIT)
    adv = advantages[legal]
    adv = adv - float(adv.mean())
    centered = np.zeros(ctx.n_heroes, dtype=np.float64)
    centered[legal] = adv
    env_lambda = os.environ.get("KPLBP_ROSMO_LAMBDA")
    if env_lambda is not None:
        try:
            lam = max(0.02, float(env_lambda))
        except ValueError:
            lam = max(0.10, float(adv.std()))
    else:
        lam = max(0.10, float(adv.std()))
    log_prior = np.log(np.maximum(prior, 1e-12))
    scores = log_prior + centered / lam
    task.meta["p1_search_rosmo_lambda"] = float(lam)
    task.meta["p1_search_sims"] = 0
    return _finalize(task, scores, mask)


def greedy_same_budget(task: DecisionTask, ctx: AlgorithmContext, *, budget: int | None = None,
                       max_k: int = MAX_ROOT_CANDIDATES) -> np.ndarray:
    """DIAGNOSTIC ONLY (not registered): same-budget greedy proxy baseline.

    Uses the same number of ProxyValue leaf evaluations as the search scorers
    but no determinization vote, Gumbel or regularization: it averages the
    V_SEARCH leaf over ``budget`` hidden samples and takes the argmax.  Compare
    against this, not against a zero-compute baseline, when reporting any
    mechanism difference.
    """
    sims = _sim_budget(task, ctx) if budget is None else int(budget)
    mask = np.asarray(task.legal_mask, dtype=bool)
    prior = _policy_prior(task, ctx)
    pv = _get_proxy()
    rng = _rng(task, "greedy_diagnostic")
    own, opp_public = _public_picks(task)
    samples = _sample_hidden_hands(task, ctx, prior, sims, rng, own, opp_public)
    cands = _candidates(prior, max_k=max_k)
    prior_order = np.argsort(-prior, kind="stable")
    totals = np.zeros(len(cands), dtype=np.float64)
    for hidden in samples:
        for k, j in enumerate(cands):
            totals[k] += _leaf_value(pv, task, ctx, int(j), hidden, own, prior_order, V_SEARCH)
    scores = np.log(np.maximum(prior, 1e-12))
    scores[cands] += totals / max(1, len(samples))
    task.meta["p1_search_sims"] = int(sims)
    return _finalize(task, scores, mask)
