"""Reduced-game equilibrium / regret scorers for the unified KPL BP benchmark.

WHAT THIS MODULE IS
-------------------
Four legal-action scorers registered in :mod:`kplbp.bench.algorithms`:

* ``rm_plus_reduced``   - regret matching+ on every information set of a reduced hero game;
* ``cfr_plus_reduced``  - CFR+ (RM+ with alternating player updates) on that game;
* ``dcfr_reduced``      - DCFR(alpha=1.5, beta=0, gamma=2) on that game;
* ``qre_logit``         - quantal-response (logit) fixed point with lambda fitted lazily
                          on train-split logged coach actions.

The reduced game is a short, alternating hero draft over the top-K heroes by
meta/frequency (K=10 default, clamped to <=10).  Information sets are a *coarse
abstraction*: an agent sees its own chosen heroes and only the ROLES (not the
identities) of the opponent's chosen heroes.  This makes the game genuinely
imperfect-information while keeping the public tree tiny (K=10, 4 plies =>
~5.9k nodes, well under a second per solve on CPU).

PAYOFF -- TRANSPARENT PROXY, NOT A VALUE MODEL
----------------------------------------------
Terminal utility for the acting side is

    u_0 = 2 * ctx.proxy_game_win(own, opp, task.side, score_diff) - 1,

i.e. a zero-sum transform of the documented meta-rate lineup-strength logistic
in ``kplbp.bench.algorithms.AlgorithmContext.proxy_game_win``.  No trained win
model is used: the project's best per-game signal is AUC ~0.61 and the value
track is NO-GO (``src/kplbp/search/proxy_value.py`` header,
``reports/research_conclusions_202611.md`` section 5,
``docs/bp_math_foundations.md`` sections 1.4/4.3/7).  QRE's lambda is fitted to
logged coach actions (a behaviour log-likelihood), which is imitation, not win
quality.  Every registered scorer carries a ``caveats`` string saying so.

Exploitability (abstract-game best response) is computed for every solve and
written to ``task.meta['gt_exploitability']`` together with per-player best
response gains.  It is exploitability *of the misspecified proxy game* and has
no deployment meaning.

REGISTRATION / IMPORT
---------------------
Registration happens at import time (the ``@register`` decorators below).
This module is deliberately not imported by the existing runner, and this file
may not modify that runner; to expose the four scorers in ``registry()``, the
integrating runner must import this module once, e.g.::

    import kplbp.bench.algo_gametheory  # noqa: F401

Reuse/caching is attached to ``ctx`` (``_gt_tree_cache``, ``_gt_reduced_cache``,
``_gt_qre_lambda``); no existing file is modified.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

from kplbp.bench.algorithms import AlgorithmContext, legal_probs, register
from kplbp.bench.tasks import DecisionTask

__all__ = [
    "GameTheoryConfig",
    "DEFAULT_CONFIG",
    "rm_plus_reduced",
    "cfr_plus_reduced",
    "dcfr_reduced",
    "qre_logit",
]


# ---------------------------------------------------------------------------
# configuration (all bounded for CPU)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GameTheoryConfig:
    """Knobs for the reduced game.  Override via ``ctx.gt_config`` (dataclass or dict)."""

    K: int = 10               # reduced hero-pool size; clamped to [2, 10]
    horizon: int = 4          # number of alternating draft plies; clamped to [2, 6]
    iterations: int = 12      # regret iterations; clamped to [8, 120]
    floor_mass: float = 0.05  # mass reserved for legal heroes outside the reduced pool
    alpha: float = 1.5        # DCFR positive-regret discount exponent
    beta: float = 0.0         # DCFR negative-regret discount exponent
    gamma: float = 2.0        # DCFR average-strategy discount exponent
    qre_steps: int = 8        # QRE fixed-point iterations
    br_steps: int = 3         # best-response inner iterations for exploitability
    qre_lambda_fallback: float = 1.0  # used when no train-split logs are available


DEFAULT_CONFIG = GameTheoryConfig()


def _cfg(ctx: AlgorithmContext) -> GameTheoryConfig:
    raw = getattr(ctx, "gt_config", None)
    if raw is None:
        base = DEFAULT_CONFIG
    elif isinstance(raw, GameTheoryConfig):
        base = raw
    elif isinstance(raw, dict):
        known = {f.name for f in fields(GameTheoryConfig)}
        base = GameTheoryConfig(**{k: v for k, v in raw.items() if k in known})
    else:
        base = DEFAULT_CONFIG
    return replace(
        base,
        K=int(np.clip(base.K, 2, 10)),
        horizon=int(np.clip(base.horizon, 2, 6)),
        iterations=int(np.clip(base.iterations, 8, 120)),
        qre_steps=int(np.clip(base.qre_steps, 1, 40)),
        br_steps=int(np.clip(base.br_steps, 1, 20)),
        floor_mass=float(np.clip(base.floor_mass, 0.0, 0.5)),
    )


# ---------------------------------------------------------------------------
# reduced hero pool
# ---------------------------------------------------------------------------


def _reduced_ids(ctx: AlgorithmContext, task: DecisionTask, cfg: GameTheoryConfig) -> tuple[int, ...]:
    """Top-K heroes by meta rate, with a small recent-frequency tie-break."""
    cache: dict[Any, tuple[int, ...]] = ctx.__dict__.setdefault("_gt_reduced_cache", {})
    key = (task.phase, str(task.as_of_date)[:10], cfg.K)
    if key in cache:
        return cache[key]
    meta = np.asarray(
        ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate,
        dtype=np.float64,
    )
    try:
        freq = np.log1p(ctx.window_counts(task.as_of_date, task.phase))
        tie = freq / max(1.0, float(freq.max()))
    except Exception:  # synthetic tables have no builder
        tie = np.zeros_like(meta)
    score = meta + 1e-3 * tie
    n = min(cfg.K, len(score))
    top = np.argsort(-score, kind="stable")[:n]
    ids = tuple(int(ctx.hero_ids[int(i)]) for i in top)
    cache[key] = ids
    return ids


# ---------------------------------------------------------------------------
# reduced extensive-form tree
# ---------------------------------------------------------------------------


@dataclass
class _ReducedTree:
    K: int
    horizon: int
    n_nodes: int
    n_infosets: int
    node_player: np.ndarray            # (n_nodes,) 0/1/-1
    node_infoset: np.ndarray           # (n_nodes,) int
    node_children: np.ndarray          # (n_nodes, K) child id or -1
    node_children_list: list[tuple[int, ...]]  # fast Python-int view for the walkers
    node_legal: list[tuple[int, ...]]
    terminal_nodes: np.ndarray         # indices of leaf nodes
    terminal_own0: list[tuple[int, ...]]
    terminal_opp1: list[tuple[int, ...]]
    terminal_mask: np.ndarray          # (n_nodes,) bool
    root: int
    root_infoset: int
    reduced_ids: tuple[int, ...]


def _build_tree(reduced_ids: tuple[int, ...], hero_ids: tuple[int, ...],
                table: Any, cfg: GameTheoryConfig) -> _ReducedTree:
    K, H = len(reduced_ids), cfg.horizon
    pos = {int(h): i for i, h in enumerate(hero_ids)}
    roles_all = np.asarray(table.role_onehot, dtype=np.float64)
    role_idx_all = np.argmax(roles_all, axis=1) if roles_all.size else np.zeros(len(hero_ids), dtype=int)
    role_of_action = np.asarray(
        [role_idx_all[pos[int(h)]] for h in reduced_ids], dtype=np.int64
    )

    node_player: list[int] = []
    node_infoset: list[int] = []
    node_children: list[list[int]] = []
    node_legal: list[tuple[int, ...]] = []
    info_map: dict[Any, int] = {}
    terminal_nodes: list[int] = []
    terminal_own0: list[tuple[int, ...]] = []
    terminal_opp1: list[tuple[int, ...]] = []

    def add(ply: int, chosen: tuple[int, ...],
            own0: tuple[int, ...], own1: tuple[int, ...]) -> int:
        nid = len(node_player)
        node_player.append(-1)
        node_infoset.append(-1)
        node_children.append([-1] * K)
        node_legal.append(())
        if ply >= H:
            terminal_nodes.append(nid)
            terminal_own0.append(own0)
            terminal_opp1.append(own1)
            return nid
        p = ply % 2  # acting side (player 0) moves first
        own = own0 if p == 0 else own1
        opp = own1 if p == 0 else own0
        # Coarse observation: own hero identities + opponent ROLES only.
        opp_roles = tuple(sorted(int(role_of_action[a]) for a in opp))
        key = (p, ply, tuple(own), opp_roles)
        iid = info_map.get(key)
        if iid is None:
            iid = len(info_map)
            info_map[key] = iid
        node_player[nid] = p
        node_infoset[nid] = iid
        legal = tuple(a for a in range(K) if a not in chosen)
        node_legal[nid] = legal
        for a in legal:
            child = add(
                ply + 1, chosen + (a,),
                own0 + (a,) if p == 0 else own0,
                own1 + (a,) if p == 1 else own1,
            )
            node_children[nid][a] = child
        return nid

    root = add(0, (), (), ())
    n_nodes = len(node_player)
    terminal_mask = np.zeros(n_nodes, dtype=bool)
    terminal_mask[np.asarray(terminal_nodes, dtype=np.int64)] = True
    return _ReducedTree(
        K=K, horizon=H, n_nodes=n_nodes, n_infosets=len(info_map),
        node_player=np.asarray(node_player, dtype=np.int64),
        node_infoset=np.asarray(node_infoset, dtype=np.int64),
        node_children=np.asarray(node_children, dtype=np.int64).reshape(n_nodes, K),
        node_children_list=[tuple(row) for row in node_children],
        node_legal=node_legal,
        terminal_nodes=np.asarray(terminal_nodes, dtype=np.int64),
        terminal_own0=terminal_own0, terminal_opp1=terminal_opp1,
        terminal_mask=terminal_mask, root=root,
        root_infoset=node_infoset[root], reduced_ids=reduced_ids,
    )


def _tree_for(ctx: AlgorithmContext, reduced_ids: tuple[int, ...],
              cfg: GameTheoryConfig) -> _ReducedTree:
    cache: dict[Any, _ReducedTree] = ctx.__dict__.setdefault("_gt_tree_cache", {})
    key = (reduced_ids, cfg.horizon)
    if key not in cache:
        if len(cache) >= 64:  # bounded memory across many distinct decisions
            cache.clear()
        cache[key] = _build_tree(reduced_ids, ctx.hero_ids, ctx.table, cfg)
    return cache[key]


def _terminal_payoffs(ctx: AlgorithmContext, task: DecisionTask,
                      tree: _ReducedTree) -> np.ndarray:
    """Transparent zero-sum proxy utility (NOT a value model).

    This is the *same formula* as ``ctx.proxy_game_win`` --
    ``p_blue = sigmoid(3*(strength_blue - strength_red) + 0.08*score_diff_blue)``
    with ``strength = mean(meta_pick_rate)`` and default 0.35 for an empty lineup
    -- evaluated in closed form over the reduced tree's precomputed leaf index
    lists.  Calling the helper itself once per leaf (~5k times) would rebuild a
    100-entry dict each call and dominate runtime; the algebra is identical.
    """
    payoffs = np.zeros(tree.n_nodes, dtype=np.float64)
    state = task.state
    picks_fn = getattr(state, "picks", None)
    base_own = [int(h) for h in picks_fn(task.side)] if callable(picks_fn) else []
    opp_side = "red" if task.side == "blue" else "blue"
    base_opp = [int(h) for h in picks_fn(opp_side)] if callable(picks_fn) else []
    s_blue = int(getattr(state, "series_score_blue", 0) or 0)
    s_red = int(getattr(state, "series_score_red", 0) or 0)
    diff_blue = s_blue - s_red

    meta = np.asarray(ctx.table.meta_pick_rate, dtype=np.float64)
    pos = {int(h): i for i, h in enumerate(ctx.hero_ids)}

    def index_of(heroes: list[int]) -> list[int]:
        return [pos[int(h)] for h in heroes if int(h) in pos]

    own_i, opp_i = index_of(base_own), index_of(base_opp)
    own_sum = float(meta[own_i].sum()) if own_i else 0.0
    opp_sum = float(meta[opp_i].sum()) if opp_i else 0.0
    rmeta = [float(meta[pos[int(h)]]) for h in tree.reduced_ids]
    for k, nid in enumerate(tree.terminal_nodes):
        local0, local1 = tree.terminal_own0[k], tree.terminal_opp1[k]
        sum0 = own_sum + sum(rmeta[a] for a in local0)
        sum1 = opp_sum + sum(rmeta[a] for a in local1)
        if task.side == "blue":
            blue_sum, blue_n = sum0, len(own_i) + len(local0)
            red_sum, red_n = sum1, len(opp_i) + len(local1)
        else:
            blue_sum, blue_n = sum1, len(opp_i) + len(local1)
            red_sum, red_n = sum0, len(own_i) + len(local0)
        s_b = blue_sum / blue_n if blue_n else 0.35
        s_r = red_sum / red_n if red_n else 0.35
        diff = 3.0 * (s_b - s_r) + 0.08 * diff_blue
        p_blue = 1.0 / (1.0 + math.exp(-diff))
        payoffs[nid] = 2.0 * p_blue - 1.0
    return payoffs


# ---------------------------------------------------------------------------
# tree walkers
# ---------------------------------------------------------------------------


def _cfr_walk(tree: _ReducedTree, payoffs: np.ndarray,
              strategies: list[np.ndarray], update_player: int,
              acc_cfv: np.ndarray, acc_wt: np.ndarray,
              acc_reach: np.ndarray, acc_opp_reach: np.ndarray) -> float:
    """Full-tree CFR traversal; accumulates counterfactual values for one player.

    Accumulators are numpy arrays for the caller, but the inner loop uses plain
    Python lists (a ~2-4x speedup over scalar numpy indexing on ~6k nodes).
    """
    children = tree.node_children_list
    infoset = tree.node_infoset.tolist()
    player = tree.node_player.tolist()
    legal = tree.node_legal
    terminal = tree.terminal_mask.tolist()
    pay = payoffs.tolist()
    cfv = acc_cfv.tolist()
    wt = acc_wt.tolist()
    reach = acc_reach.tolist()
    opp_reach = acc_opp_reach.tolist()
    # Convert rows once per infoset (185) rather than once per node visit (~6k).
    s0 = strategies[0].tolist()
    s1 = strategies[1].tolist()

    def rec(nid: int, pi0: float, pi1: float) -> float:
        if terminal[nid]:
            return pay[nid]
        i = infoset[nid]
        p = player[nid]
        sig = (s0 if p == 0 else s1)[i]
        if p == update_player:
            pi_opp = pi1 if p == 0 else pi0
            reach[i] += pi0 if p == 0 else pi1
            opp_reach[i] += pi_opp
        total = 0.0
        for a in legal[nid]:
            child = children[nid][a]
            prob = sig[a]
            if p == 0:
                vc = rec(child, pi0 * prob, pi1)
            else:
                vc = rec(child, pi0, pi1 * prob)
            total += prob * vc
            if p == update_player:
                vp = vc if p == 0 else -vc
                cfv[i][a] += pi_opp * vp
                wt[i] += pi_opp * prob * vp
        return total

    out = rec(tree.root, 1.0, 1.0)
    acc_cfv[:] = cfv
    acc_wt[:] = wt
    acc_reach[:] = reach
    acc_opp_reach[:] = opp_reach
    return out


def _profile_value(tree: _ReducedTree, payoffs: np.ndarray,
                   s0: np.ndarray, s1: np.ndarray) -> float:
    """Expected u0 of a behaviour-strategy profile on the reduced tree."""
    children = tree.node_children_list
    infoset = tree.node_infoset.tolist()
    player = tree.node_player.tolist()
    legal = tree.node_legal
    terminal = tree.terminal_mask.tolist()
    pay = payoffs.tolist()
    profiles = (s0.tolist(), s1.tolist())

    def rec(nid: int) -> float:
        if terminal[nid]:
            return pay[nid]
        p = player[nid]
        sig = profiles[p][infoset[nid]]
        total = 0.0
        for a in legal[nid]:
            total += sig[a] * rec(children[nid][a])
        return total

    return rec(tree.root)


def _best_response_value(tree: _ReducedTree, payoffs: np.ndarray,
                         profile: list[np.ndarray], p: int,
                         cfg: GameTheoryConfig) -> float:
    """Best-response utility for player p against the opponent's average strategy.

    The best response is computed at the same abstract information sets (it may
    not condition on hidden opponent identities), via counterfactual action
    values and a short best-response iteration.
    """
    n_i, K = tree.n_infosets, tree.K
    br = np.full((n_i, K), 1.0 / K, dtype=np.float64)
    for _ in range(cfg.br_steps):
        acc_cfv = np.zeros((n_i, K), dtype=np.float64)
        acc_wt = np.zeros(n_i, dtype=np.float64)
        acc_reach = np.zeros(n_i, dtype=np.float64)
        acc_opp_reach = np.zeros(n_i, dtype=np.float64)
        br_profile = [profile[0].copy(), profile[1].copy()]
        br_profile[p] = br
        _cfr_walk(tree, payoffs, br_profile, p, acc_cfv, acc_wt, acc_reach, acc_opp_reach)
        q = acc_cfv / np.maximum(acc_opp_reach[:, None], 1e-9)
        is_best = q >= (q.max(axis=1, keepdims=True) - 1e-12)
        br = is_best / np.maximum(is_best.sum(axis=1, keepdims=True), 1.0)
    br_profile = [profile[0].copy(), profile[1].copy()]
    br_profile[p] = br
    return _profile_value(tree, payoffs, br_profile[0], br_profile[1])


def _exploitability(tree: _ReducedTree, payoffs: np.ndarray,
                    profile: list[np.ndarray], cfg: GameTheoryConfig) -> tuple[float, float, float]:
    """Return (mean exploitability, p0 BR gain, p1 BR gain) in u0 units."""
    v_prof = _profile_value(tree, payoffs, profile[0], profile[1])
    g0 = _best_response_value(tree, payoffs, profile, 0, cfg) - v_prof
    v_br1 = _best_response_value(tree, payoffs, profile, 1, cfg)
    g1 = v_prof - v_br1  # player 1's utility is -u0
    return 0.5 * (abs(g0) + abs(g1)), float(g0), float(g1)


# ---------------------------------------------------------------------------
# solvers
# ---------------------------------------------------------------------------


def _normalize_positive(mat: np.ndarray, fallback: float) -> np.ndarray:
    pos = np.maximum(mat, 0.0)
    s = pos.sum(axis=1, keepdims=True)
    return np.where(s > 1e-15, pos / np.maximum(s, 1e-15), fallback)


def _solve_regret(tree: _ReducedTree, payoffs: np.ndarray,
                  cfg: GameTheoryConfig, mode: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Regret matching+ / CFR+ / DCFR on the abstract reduced game."""
    n_i, K = tree.n_infosets, tree.K
    regrets = np.zeros((2, n_i, K), dtype=np.float64)
    avg = np.zeros((2, n_i, K), dtype=np.float64)
    avg_w = np.zeros((2, n_i), dtype=np.float64)
    strategies = [np.full((n_i, K), 1.0 / K) for _ in range(2)]

    for t in range(1, cfg.iterations + 1):
        updaters = ((t - 1) % 2,) if mode == "cfr_plus" else (0, 1)
        for p in updaters:
            acc_cfv = np.zeros((n_i, K), dtype=np.float64)
            acc_wt = np.zeros(n_i, dtype=np.float64)
            acc_reach = np.zeros(n_i, dtype=np.float64)
            acc_opp_reach = np.zeros(n_i, dtype=np.float64)
            _cfr_walk(tree, payoffs, strategies, p, acc_cfv, acc_wt, acc_reach, acc_opp_reach)
            r = acc_cfv - acc_wt[:, None]
            if mode == "dcfr":
                d_pos = (t ** cfg.alpha) / (t ** cfg.alpha + 1.0)
                d_neg = (t ** cfg.beta) / (t ** cfg.beta + 1.0)
                prev = regrets[p]
                regrets[p] = np.where(prev > 0.0, prev * d_pos, prev * d_neg) + r
                d_avg = (t / (t + 1.0)) ** cfg.gamma
                avg[p] *= d_avg
                avg[p] += acc_reach[:, None] * strategies[p]
                avg_w[p] = avg_w[p] * d_avg + acc_reach
            else:
                regrets[p] = np.maximum(0.0, regrets[p] + r)
                avg[p] += acc_reach[:, None] * strategies[p]
                avg_w[p] += acc_reach
            strategies[p] = _normalize_positive(regrets[p], 1.0 / K)

    avg_profile = [
        np.where(avg_w[p][:, None] > 1e-15,
                 avg[p] / np.maximum(avg_w[p][:, None], 1e-15), 1.0 / K)
        for p in (0, 1)
    ]
    # RM+ reports the current (last-iteration) strategy; CFR+/DCFR report the
    # accumulated/discounted average strategy, as in the literature.
    profile = strategies if mode == "rm_plus" else avg_profile
    return profile[0][tree.root_infoset].copy(), profile


def _solve_qre(tree: _ReducedTree, payoffs: np.ndarray,
               cfg: GameTheoryConfig, lam: float) -> tuple[np.ndarray, list[np.ndarray]]:
    """Quantal-response logit fixed point: sigma_i(a|I) = softmax(lam * Q_i(I,a))."""
    n_i, K = tree.n_infosets, tree.K
    strategies = [np.full((n_i, K), 1.0 / K) for _ in range(2)]
    for _ in range(cfg.qre_steps):
        for p in (0, 1):
            acc_cfv = np.zeros((n_i, K), dtype=np.float64)
            acc_wt = np.zeros(n_i, dtype=np.float64)
            acc_reach = np.zeros(n_i, dtype=np.float64)
            acc_opp_reach = np.zeros(n_i, dtype=np.float64)
            _cfr_walk(tree, payoffs, strategies, p, acc_cfv, acc_wt, acc_reach, acc_opp_reach)
            q = acc_cfv / np.maximum(acc_opp_reach[:, None], 1e-9)
            z = lam * q
            z -= z.max(axis=1, keepdims=True)
            e = np.exp(z)
            strategies[p] = e / np.maximum(e.sum(axis=1, keepdims=True), 1e-15)
    return strategies[0][tree.root_infoset].copy(), strategies


# ---------------------------------------------------------------------------
# QRE lambda: lazy MLE on train-split logged coach actions
# ---------------------------------------------------------------------------


def _fit_qre_lambda(ctx: AlgorithmContext, cfg: GameTheoryConfig) -> float:
    """Fit the logit precision lambda once, only from train-split behaviour logs.

    Uses the same conditional-frequency table as ``ctx.imitation_scores``; it is
    built from games with ``date_str < ctx.train_cutoff`` only, so no test/forward
    decision leaks into the calibration.  The fit is in-sample on train (the
    smoothed table is both feature and label) and is a behaviour likelihood,
    not a win-quality estimate -- recorded in the scorer caveats.
    """
    cached = getattr(ctx, "_gt_qre_lambda", None)
    if cached is not None:
        return float(cached)
    lam = float(cfg.qre_lambda_fallback)
    builder = getattr(ctx, "builder", None)
    if builder is not None:
        try:
            ctx._ensure_imitation()
            counts = ctx._imitation
            if counts is not None and float(counts.sum()) > 0.0:
                base_ban = np.asarray(ctx.table.meta_ban_rate, dtype=np.float64)
                base_pick = np.asarray(ctx.table.meta_pick_rate, dtype=np.float64)
                alpha = 25.0
                best_ll = -math.inf
                for cand in np.arange(0.1, 8.01, 0.1):
                    ll = 0.0
                    for ph in (0, 1):
                        prior = np.clip(base_ban if ph == 0 else base_pick, 1e-4, 1.0)
                        for side in (0, 1):
                            for gb in range(8):
                                c = counts[ph, side, gb]
                                if float(c.sum()) <= 0.0:
                                    continue
                                cond = (c + alpha * prior) / (float(c.sum()) + alpha)
                                s = np.log(np.clip(cond, 1e-9, 1.0))
                                z = float(cand) * s
                                z -= z.max()
                                e = np.exp(z)
                                e /= e.sum()
                                ll += float(c @ np.log(np.clip(e, 1e-12, None)))
                    if ll > best_ll:
                        best_ll = ll
                        lam = float(cand)
        except Exception:
            lam = float(cfg.qre_lambda_fallback)
    ctx._gt_qre_lambda = lam
    return lam


# ---------------------------------------------------------------------------
# map the reduced strategy back to the full legal hero vector
# ---------------------------------------------------------------------------


def _to_full_vector(ctx: AlgorithmContext, task: DecisionTask,
                    reduced_ids: tuple[int, ...], root_probs: np.ndarray,
                    cfg: GameTheoryConfig) -> np.ndarray:
    """Blend the reduced strategy with a legal prior floor, then legal_probs().

    The floor is what guarantees strictly positive mass on *every* legal hero
    (the benchmark's contract) while zeroing illegal heroes exactly.
    """
    mask = np.asarray(task.legal_mask, dtype=bool)
    base = np.asarray(
        ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate,
        dtype=np.float64,
    ) + 1e-6
    prior = np.where(mask, base, 0.0)
    prior_sum = float(prior.sum())
    if prior_sum <= 0.0:
        prior = mask.astype(np.float64)
        prior_sum = float(prior.sum())

    reduced_pos = {int(h): i for i, h in enumerate(reduced_ids)}
    elig = np.asarray(
        [i for i in np.flatnonzero(mask) if int(ctx.hero_ids[int(i)]) in reduced_pos],
        dtype=np.int64,
    )
    if elig.size < 2:  # degenerate state: fall back to the legal meta prior
        return legal_probs(base, mask)

    root = np.clip(np.asarray(root_probs, dtype=np.float64), 0.0, None)
    root_sum = float(root.sum())
    if not math.isfinite(root_sum) or root_sum <= 0.0:
        return legal_probs(base, mask)

    reduced_mass = np.zeros(ctx.n_heroes, dtype=np.float64)
    for i in elig:
        reduced_mass[int(i)] = root[reduced_pos[int(ctx.hero_ids[int(i)])]]
    reduced_mass /= max(float(reduced_mass.sum()), 1e-15)

    floor = cfg.floor_mass
    p = (1.0 - floor) * reduced_mass + floor * (prior / prior_sum)
    p = np.where(mask, p, 0.0)
    return legal_probs(np.log(np.clip(p, 1e-12, None)), mask)


# ---------------------------------------------------------------------------
# shared caveats + entry point
# ---------------------------------------------------------------------------

_CAVEAT_HEAD = (
    "MECHANISM TEST ONLY, not evidence of stronger BP: the reduced-game payoff is the "
    "transparent meta-rate lineup-strength proxy ctx.proxy_game_win (2*p-1), NOT a credible "
    "win model; best per-game AUC is ~0.61 and the value/search track is NO-GO "
    "(src/kplbp/search/proxy_value.py header; reports/research_conclusions_202611.md section 5; "
    "docs/bp_math_foundations.md sections 1.4/4.3/7). "
)

_CAVEAT_TAIL = (
    " The regret/exploitability guarantee holds only for this misspecified abstract game "
    "(top-K heroes, 4-ply role-abstraction), so neither a low exploitability nor coach "
    "agreement implies a deployable advantage. Exploitability/best-response are recorded in "
    "task.meta['gt_exploitability'/'gt_br_gain_p0'/'gt_br_gain_p1']."
)


def _score(task: DecisionTask, ctx: AlgorithmContext, mode: str) -> np.ndarray:
    cfg = _cfg(ctx)
    reduced = _reduced_ids(ctx, task, cfg)
    tree = _tree_for(ctx, reduced, cfg)
    payoffs = _terminal_payoffs(ctx, task, tree)
    if mode == "qre":
        lam = _fit_qre_lambda(ctx, cfg)
        root_probs, profile = _solve_qre(tree, payoffs, cfg, lam)
    else:
        lam = None
        root_probs, profile = _solve_regret(tree, payoffs, cfg, mode)
    expl, g0, g1 = _exploitability(tree, payoffs, profile, cfg)
    task.meta.update({
        "gt_mode": mode,
        "gt_K": tree.K,
        "gt_horizon": tree.horizon,
        "gt_iterations": cfg.iterations if mode != "qre" else cfg.qre_steps,
        "gt_n_infosets": tree.n_infosets,
        "gt_payoff": "proxy_win_meta_logistic",
        "gt_exploitability": float(expl),
        "gt_br_gain_p0": float(g0),
        "gt_br_gain_p1": float(g1),
    })
    if lam is not None:
        task.meta["gt_qre_lambda"] = float(lam)
    return _to_full_vector(ctx, task, reduced, root_probs, cfg)


@register(
    "rm_plus_reduced",
    description="Regret matching+ at every information set of a reduced top-K hero draft game",
    surrogate=True,
    reused_asset="none (transparent proxy from ctx.proxy_game_win + HeroTable meta rates)",
    caveats=_CAVEAT_HEAD
    + "RM+ uses counterfactual regrets with negative regrets clipped to zero and reports the "
      "current (last-iteration) strategy; it converges to coarse correlated equilibrium, not "
      "necessarily Nash." + _CAVEAT_TAIL,
)
def rm_plus_reduced(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _score(task, ctx, "rm_plus")


@register(
    "cfr_plus_reduced",
    description="CFR+ (RM+ with alternating updates and average strategy) on the reduced hero game",
    surrogate=True,
    reused_asset="none (transparent proxy from ctx.proxy_game_win + HeroTable meta rates)",
    caveats=_CAVEAT_HEAD
    + "CFR+ alternates which player is updated each iteration and returns the reach-weighted "
      "average strategy; only the reduced abstract game is solved." + _CAVEAT_TAIL,
)
def cfr_plus_reduced(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _score(task, ctx, "cfr_plus")


@register(
    "dcfr_reduced",
    description="DCFR (alpha=1.5, beta=0, gamma=2) on the reduced hero game",
    surrogate=True,
    reused_asset="none (transparent proxy from ctx.proxy_game_win + HeroTable meta rates)",
    caveats=_CAVEAT_HEAD
    + "DCFR discounts positive regrets by t^1.5/(t^1.5+1), negative regrets by 1/2, and the "
      "average strategy by (t/(t+1))^2; hyperparameters are the published defaults, not tuned "
      "on KPL data." + _CAVEAT_TAIL,
)
def dcfr_reduced(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _score(task, ctx, "dcfr")


@register(
    "qre_logit",
    description="Quantal-response logit with lambda fitted lazily on train-split coach actions",
    surrogate=True,
    reused_asset="train-split coach-action log-likelihood via ctx imitation counts",
    caveats=_CAVEAT_HEAD
    + "lambda is a lazy MLE over train-split logged coach actions under a smoothed "
      "conditional-frequency table (in-sample on train; behaviour likelihood, not win quality); "
      "the logit QRE fixed point is solved on the same proxy reduced game. QRE != Nash and its "
      "lambda may absorb the same bias as the earlier feature-engineering negatives."
    + _CAVEAT_TAIL,
)
def qre_logit(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _score(task, ctx, "qre")
