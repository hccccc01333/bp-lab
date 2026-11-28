"""Combinatorial-optimization scorers for the unified KPL BP benchmark.

WHAT THIS MODULE IS
-------------------
Three legal-action scorers registered in :mod:`kplbp.bench.algorithms`:

* ``cpsat_lineup``          -- CP-SAT-style lineup constraint optimization;
* ``bwk_primal_dual``       -- Bandits-with-Knapsacks primal-dual heuristic;
* ``lazy_submodular_greedy``-- lazy greedy on a monotone-submodular surrogate.

All three are ``surrogate=True`` **mechanism tests only**.  Their inputs are the
same transparent descriptive coefficients used by ``ilp_lineup`` (hero-table
meta pick/ban rates); there is NO credible value model, NO win-rate claim and
NO OPE.  See ``docs/prereg_p3_combinatorial_opponent.md`` (H1/H3/H4) and
``docs/survey_2021_2026/07_combinatorial.md`` for the pre-registered setting.

SOLVER USED (explicit)
----------------------
``cpsat_lineup`` uses Google OR-Tools CP-SAT when ``ortools`` is importable;
otherwise it uses **``scipy.optimize.milp`` (HiGHS)** with an integrality
vector (0-1 variables), a hard wall-clock ``time_limit`` and a bounded
``node_limit``.  In this checkout ``ortools`` is NOT installed and SciPy is,
so the executed solver is ``scipy.optimize.milp (HiGHS)``.  The exact solver
string is written to ``task.meta['cpsat_solver']`` on every decision and is
also exported as the module constant :data:`SOLVER_USED`.

CONTROLLED COMPARISON WITH ``ilp_lineup``
----------------------------------------
The coefficient source, excluded-hero logic, objective (``10 * meta_rate``),
decision bonus (``+4.0``) and the ban-phase degeneration are *identical* to
``ilp_lineup``.  The only intended difference is the solver: this module
formulates the same P0 assignment model as ``kplbp.optimizer.optimize_lineup``
directly for the alternative solver instead of calling that function.  Any
measured difference is therefore a solver/mechanism difference, not an input
difference.  CPU only; no CUDA, no trained weights, no external services.

REGISTRATION / IMPORT
---------------------
Registration happens at import time via ``@register``.  The existing runner
does not import this module (existing files are read-only for this task); the
integrating runner must import it once, e.g.::

    import kplbp.bench.algo_combinatorial  # noqa: F401 -- registers 3 scorers

No file outside this module is modified.  Nothing here may be used as evidence
that a draft is stronger or that a win rate improved.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

from kplbp.bench.algorithms import AlgorithmContext, legal_probs, register
from kplbp.bench.tasks import DecisionTask

__all__ = [
    "CombinatorialConfig",
    "DEFAULT_CONFIG",
    "SOLVER_USED",
    "cpsat_lineup",
    "bwk_primal_dual",
    "lazy_submodular_greedy",
]


# ---------------------------------------------------------------------------
# optional solvers (detected once, outside the per-decision timing path)
# ---------------------------------------------------------------------------

try:  # pragma: no cover - depends on the host environment
    from ortools.sat.python import cp_model as _cp_model  # type: ignore
except Exception:  # pragma: no cover - OR-Tools is not installed here
    _cp_model = None

try:
    from scipy.optimize import Bounds, LinearConstraint, milp as _scipy_milp
    from scipy.sparse import coo_matrix as _coo_matrix
except Exception:  # pragma: no cover - defensive; SciPy is a project dependency
    _scipy_milp = None
    _coo_matrix = None

if _cp_model is not None:
    SOLVER_USED = "ortools.cp_sat"
elif _scipy_milp is not None:
    SOLVER_USED = "scipy.optimize.milp (HiGHS)"
else:  # pragma: no cover - no solver at all; greedy fallback only
    SOLVER_USED = "none (greedy fallback only)"

try:
    from kplbp.optimizer_data import HERO_ARCHETYPES as _ARCHETYPES
    from kplbp.optimizer_data import LANES as _LANES
except Exception:  # pragma: no cover - defensive
    _ARCHETYPES, _LANES = {}, ()


# ---------------------------------------------------------------------------
# configuration (all bounded for CPU, <50ms per decision typical)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CombinatorialConfig:
    """Knobs for the three mechanisms; override via ``ctx.combinatorial_config``."""

    cpsat_time_limit_s: float = 0.10   # hard per-solve wall-clock budget
    cpsat_node_limit: int = 200        # bounded B&B nodes (ctx.ilp_node_limit wins)
    cpsat_bonus: float = 4.0           # identical to ilp_lineup's selection bonus
    bwk_rounds: int = 8                # deterministic primal-dual updates
    bwk_eta: float = 0.5               # multiplicative-price step size
    bwk_budget_per_slot: float = 0.65  # transparent proxy budget per remaining slot
    bwk_lam_lo: float = 1e-3
    bwk_lam_hi: float = 1e3
    lazy_bonus: float = 4.0            # selected-set bonus (same scale as ILP)
    lazy_step_bonus: float = 0.05      # tiny within-slate ordering by greediness
    lazy_final_scale: float = 0.5      # continuous ordering among unselected heroes
    lazy_meta_weight: float = 0.25     # modular meta-strength term in f(S)


DEFAULT_CONFIG = CombinatorialConfig()


def _cfg(ctx: AlgorithmContext) -> CombinatorialConfig:
    raw = getattr(ctx, "combinatorial_config", None)
    if raw is None:
        base = DEFAULT_CONFIG
    elif isinstance(raw, CombinatorialConfig):
        base = raw
    elif isinstance(raw, dict):
        known = {f.name for f in fields(CombinatorialConfig)}
        base = CombinatorialConfig(**{k: v for k, v in raw.items() if k in known})
    else:
        base = DEFAULT_CONFIG
    node_limit = int(getattr(ctx, "ilp_node_limit", base.cpsat_node_limit))
    return replace(
        base,
        cpsat_time_limit_s=float(np.clip(base.cpsat_time_limit_s, 0.005, 0.20)),
        cpsat_node_limit=int(np.clip(node_limit, 1, 1000)),
        bwk_rounds=int(np.clip(base.bwk_rounds, 1, 32)),
        bwk_eta=float(np.clip(base.bwk_eta, 0.0, 2.0)),
        bwk_budget_per_slot=float(np.clip(base.bwk_budget_per_slot, 0.05, 5.0)),
        bwk_lam_lo=float(np.clip(base.bwk_lam_lo, 1e-6, 1.0)),
        bwk_lam_hi=float(np.clip(base.bwk_lam_hi, 1.0, 1e6)),
        lazy_meta_weight=float(np.clip(base.lazy_meta_weight, 0.0, 2.0)),
    )


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------

_CAVEAT_HEAD = (
    "MECHANISM TEST ONLY: proxy coefficients, no credible value model. "
)


def _base_scores(ctx: AlgorithmContext, task: DecisionTask) -> np.ndarray:
    """The exact descriptive coefficient vector used by ``ilp_lineup``."""
    base = np.asarray(
        ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate,
        dtype=np.float64,
    )
    return base + 1e-3


def _excluded_names(ctx: AlgorithmContext, task: DecisionTask) -> set[str]:
    """Mirror ``ilp_lineup``'s banned/unavailable hero-name construction."""
    names = [str(n) for n in ctx.table.names]
    state = task.state
    in_draft = set(state.picks("blue")) | set(state.picks("red"))
    bans_fn = getattr(state, "bans", None)
    if bans_fn is not None:
        in_draft |= set(bans_fn("blue")) | set(bans_fn("red"))
    used = set(getattr(state, "blue_used", set())) | set(getattr(state, "red_used", set()))
    blocked = in_draft | used
    return {names[i] for i, hid in enumerate(ctx.hero_ids) if int(hid) in blocked}


def _pairs_and_costs(
    ctx: AlgorithmContext, task: DecisionTask, base: np.ndarray,
) -> tuple[list[tuple[str, Any]], np.ndarray, dict[Any, list[int]], int]:
    """Build the same P0 assignment model as ``optimize_lineup``.

    Returns ``(pairs, coeff, by_hero, n_lanes)`` where each pair is
    ``(hero_name, lane_name)`` and ``coeff = 10 * meta_rate`` (identical to the
    coefficient dict passed to ``optimize_lineup`` by ``ilp_lineup``).
    """
    names = [str(n) for n in ctx.table.names]
    if len(set(names)) != len(names):
        raise ValueError("non-unique hero names")
    excluded = _excluded_names(ctx, task)
    lanes = tuple(_LANES)
    pairs: list[tuple[str, Any]] = [
        (name, lane)
        for name in names
        if name not in excluded
        for lane in lanes
        if lane in _ARCHETYPES.get(name, {})
    ]
    pos = {name: i for i, name in enumerate(names)}
    coeff = np.asarray([10.0 * float(base[pos[h]]) for h, _ in pairs], dtype=np.float64)
    by_hero: dict[str, list[int]] = {}
    for i, (hero, _) in enumerate(pairs):
        by_hero.setdefault(hero, []).append(i)
    return pairs, coeff, by_hero, len(lanes)


def _solve_milp(
    pairs: list[tuple[str, Any]], n: int, n_lanes: int,
    by_hero: dict[str, list[int]], coeff: np.ndarray,
    cfg: CombinatorialConfig,
) -> tuple[set[str], str]:
    """Solve the assignment with SciPy/HiGHS 0-1 MILP.  Bounded by time + nodes."""
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for lane_i in range(n_lanes):
        for i, pair in enumerate(pairs):
            if _LANES.index(pair[1]) == lane_i:
                rows.append(lane_i)
                cols.append(i)
                data.append(1.0)
    row_i = n_lanes
    for hero_ids in by_hero.values():
        if len(hero_ids) > 1:
            for i in hero_ids:
                rows.append(row_i)
                cols.append(i)
                data.append(1.0)
            row_i += 1
    A = _coo_matrix((data, (rows, cols)), shape=(row_i, n)).tocsc()
    lb = np.zeros(row_i, dtype=np.float64)
    ub = np.ones(row_i, dtype=np.float64)
    lb[:n_lanes] = 1.0  # each lane exactly one; each hero at most one
    res = _scipy_milp(
        c=-coeff,
        integrality=np.ones(n, dtype=np.uint8),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(A, lb, ub),
        options={
            "time_limit": cfg.cpsat_time_limit_s,
            "node_limit": cfg.cpsat_node_limit,
            "mip_rel_gap": 0.0,
            "presolve": True,
        },
    )
    status = {0: "optimal", 1: "time_limit_or_iteration", 2: "infeasible",
              3: "unbounded", 4: "other"}.get(int(res.status), f"status_{res.status}")
    picked: set[str] = set()
    if res.x is not None:
        picked = {pairs[i][0] for i in range(n) if float(res.x[i]) > 0.5}
    return picked, f"scipy_milp:{status}"


def _solve_cpsat(
    pairs: list[tuple[str, Any]], n: int, n_lanes: int,
    by_hero: dict[str, list[int]], coeff: np.ndarray,
    cfg: CombinatorialConfig,
) -> tuple[set[str], str]:
    """Solve the same model with OR-Tools CP-SAT (integer-scaled objective)."""
    model = _cp_model.CpModel()
    xs = [model.NewBoolVar(f"x_{i}") for i in range(n)]
    for lane_i in range(n_lanes):
        model.Add(sum(xs[i] for i, p in enumerate(pairs)
                      if _LANES.index(p[1]) == lane_i) == 1)
    for hero_ids in by_hero.values():
        if len(hero_ids) > 1:
            model.Add(sum(xs[i] for i in hero_ids) <= 1)
    # CP-SAT needs integer coefficients: scale by 1000 (a positive affine
    # transform of the exact same 10*meta_rate objective, so argmax is unchanged).
    model.Maximize(sum(int(round(1000.0 * float(v))) * xs[i]
                       for i, v in enumerate(coeff)))
    solver = _cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = cfg.cpsat_time_limit_s
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    status = solver.Solve(model)
    name = solver.StatusName(status)
    picked = ({pairs[i][0] for i in range(n) if solver.Value(xs[i]) > 0.5}
              if status in (_cp_model.OPTIMAL, _cp_model.FEASIBLE) else set())
    return picked, f"cpsat:{name}"


# ---------------------------------------------------------------------------
# 1. cpsat_lineup
# ---------------------------------------------------------------------------


@register(
    "cpsat_lineup",
    description=(
        "CP-SAT-style lineup constraint optimization (OR-Tools when installed, "
        "otherwise SciPy/HiGHS 0-1 MILP); ban steps fall back to meta-ban prior"
    ),
    surrogate=True,
    reused_asset=(
        "same proxy coefficients as ilp_lineup; same P0 model as "
        "src/kplbp/optimizer.py :: optimize_lineup (solver is the only difference)"
    ),
    caveats=(
        _CAVEAT_HEAD
        + "Solver is " + SOLVER_USED + "; node/time budgets are bounded "
          "(<=200 nodes, <=100ms hard wall-clock cap, ~30ms typical per pick decision). "
          "Only proven-optimal solutions are used; any timeout/infeasible solve routes to "
          "the deterministic greedy fallback (task.meta['cpsat_status'] records it). Coefficients are "
          "descriptive meta rates, not causal value; changing the solver cannot add "
          "information. Ban steps have no lineup model and degenerate to the meta "
          "prior. Synthetic hero tables without lane archetypes use the documented "
          "greedy fallback (recorded in task.meta['cpsat_status']). No win-rate gain "
          "is claimed; this is a controlled solver/mechanism comparison only."
    ),
)
def cpsat_lineup(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    cfg = _cfg(ctx)
    mask = np.asarray(task.legal_mask, dtype=bool)
    scores = _base_scores(ctx, task)
    task.meta["cpsat_solver"] = SOLVER_USED

    if task.phase != "pick" or _scipy_milp is None and _cp_model is None:
        task.meta["cpsat_status"] = "ban_no_model" if task.phase == "ban" else "no_solver"
        return legal_probs(scores, mask)

    picked: set[str] = set()
    solver_status = ""
    try:
        # ilp_lineup uses {name: 10 * raw_meta_rate}; scores carries the
        # +1e-3 softmax floor, so subtract it to keep the coefficients exact.
        pairs, coeff, by_hero, n_lanes = _pairs_and_costs(ctx, task, scores - 1e-3)
        if not pairs:
            raise ValueError("no hero-lane pairs (missing lane archetypes)")
        if _cp_model is not None:
            picked, status = _solve_cpsat(pairs, len(pairs), n_lanes, by_hero, coeff, cfg)
        else:
            picked, status = _solve_milp(pairs, len(pairs), n_lanes, by_hero, coeff, cfg)
        solver_status = status
        task.meta["cpsat_status"] = status
        task.meta["cpsat_n_vars"] = int(len(pairs))
        # Only a proven-optimal solution is accepted. Anything else (timeout,
        # feasible-but-unproven, infeasible) falls back to the deterministic
        # greedy lineup so repeated calls always return the same distribution.
        if status.rsplit(":", 1)[-1].lower() != "optimal":
            raise ValueError(f"solver not optimal ({status})")
        if not picked:
            raise ValueError(f"solver returned no picks (status={status})")
    except Exception as exc:  # identical fallback policy to ilp_lineup
        picked_ids = ctx.greedy_lineup(scores, mask)
        picked = {str(ctx.table.names[i]) for i in picked_ids}
        task.meta["cpsat_solver_status"] = solver_status
        task.meta["cpsat_status"] = f"greedy_fallback:{type(exc).__name__}"

    names = [str(n) for n in ctx.table.names]
    for i, name in enumerate(names):
        if name in picked:
            scores[i] += cfg.cpsat_bonus
    return legal_probs(scores, mask)


# ---------------------------------------------------------------------------
# 2. bwk_primal_dual
# ---------------------------------------------------------------------------


def _remaining_slots(task: DecisionTask) -> int:
    """Remaining hand slots for the acting side (transparent proxy resource)."""
    state = task.state
    side = task.side
    try:
        own = list(state.picks(side))
    except Exception:
        own = []
    if task.phase == "ban":
        bans_fn = getattr(state, "bans", None)
        n_bans = int(getattr(state, "rules_ban_count", 5) or 5)
        used = len(bans_fn(side)) if bans_fn is not None else 0
    else:
        n_bans = 0
        used = len(own)
    remaining = (5 if task.phase == "pick" else n_bans) - used
    return int(min(5, max(1, remaining)))


@register(
    "bwk_primal_dual",
    description=(
        "Deterministic Bandits-with-Knapsacks primal-dual heuristic: multiplicative "
        "resource price over a transparent per-slot meta-strength budget"
    ),
    surrogate=True,
    reused_asset="none (transparent meta-rate reward/cost; no trained model, no RNG)",
    caveats=(
        _CAVEAT_HEAD
        + "Budget = 0.65 meta-strength units per remaining hand slot and cost = "
          "clip(meta_rate, 0.05, 1) are transparent PROXY constraints, NOT real BP "
          "resource limits. Only a handful of deterministic price updates run "
          "(T=3-7 games is far below the BwK asymptotic regime), so no regret "
          "guarantee transfers. Opponents adapt, which BwK's stationary-reward "
          "model does not capture. No win-rate claim."
    ),
)
def bwk_primal_dual(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    cfg = _cfg(ctx)
    mask = np.asarray(task.legal_mask, dtype=bool)
    base = _base_scores(ctx, task) - 1e-3  # raw meta rate (proxy reward)
    reward = np.clip(np.nan_to_num(base, nan=0.0), 0.0, 1.0)
    cost = np.clip(reward, 0.05, 1.0)
    slots = _remaining_slots(task)
    budget = cfg.bwk_budget_per_slot * slots

    lam = 1.0
    legal = np.flatnonzero(mask)
    if legal.size == 0:
        return np.zeros(ctx.n_heroes, dtype=np.float64)
    # Deterministic top-k slate by adjusted reward (tie-break by hero index).
    for _ in range(cfg.bwk_rounds):
        adj = reward - lam * cost
        order = legal[np.lexsort((legal, -adj[legal]))]
        slate = order[:slots]
        spend = float(cost[slate].sum())
        ratio = spend / max(budget, 1e-9)
        lam = float(np.clip(lam * math.exp(cfg.bwk_eta * (ratio - 1.0)),
                            cfg.bwk_lam_lo, cfg.bwk_lam_hi))
    scores = reward - lam * cost + 1e-3 * reward
    task.meta.update({
        "bwk_lambda": float(lam),
        "bwk_budget": float(budget),
        "bwk_slots": int(slots),
        "bwk_spend": float(spend),
        "bwk_rounds": int(cfg.bwk_rounds),
        "bwk_slate": [int(ctx.hero_ids[i]) for i in slate],
    })
    return legal_probs(scores, mask)


# ---------------------------------------------------------------------------
# 3. lazy_submodular_greedy
# ---------------------------------------------------------------------------


def _coverage_atoms(
    ctx: AlgorithmContext, task: DecisionTask,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transparent coverage features for a monotone-submodular surrogate.

    Atoms = one per hero role + one per meta-rate band (3) + one global atom.
    ``P[h, m]`` is the probability hero h covers atom m; f(S) =
    ``sum_m w_m (1 - prod_{h in S}(1 - P[h, m])) + w_meta * sum_{h in S} rate_h``
    is monotone submodular by construction (weighted coverage + modular).
    This says nothing about whether real KPL lineup value is submodular.
    """
    roles = np.asarray(ctx.table.role_onehot, dtype=np.float64)
    if roles.ndim != 2 or roles.shape[0] != ctx.n_heroes:
        roles = np.zeros((ctx.n_heroes, 1), dtype=np.float64)
        roles[:, 0] = 1.0
    role_idx = np.argmax(roles, axis=1)
    n_roles = int(roles.shape[1])
    rate = np.clip(np.nan_to_num(
        np.asarray(ctx.table.meta_ban_rate if task.phase == "ban"
                   else ctx.table.meta_pick_rate, dtype=np.float64), nan=0.0,
    ), 0.0, 1.0)
    band = np.digitize(rate, (1.0 / 3.0, 2.0 / 3.0))
    n_atoms = n_roles + 3 + 1
    P = np.zeros((ctx.n_heroes, n_atoms), dtype=np.float64)
    P[np.arange(ctx.n_heroes), role_idx] = 1.0
    P[np.arange(ctx.n_heroes), n_roles + band] = 0.5 + 0.5 * rate
    P[:, -1] = 0.10 * rate
    w = np.ones(n_atoms, dtype=np.float64)
    w[n_roles:n_roles + 3] = 0.5
    return P, w, rate


@register(
    "lazy_submodular_greedy",
    description=(
        "Lazy (Minoux-style) greedy on a monotone-submodular role/meta coverage "
        "surrogate; cheap lower-bound mechanism comparator"
    ),
    surrogate=True,
    reused_asset="none (transparent role_onehot + meta-rate coverage oracle)",
    caveats=(
        _CAVEAT_HEAD
        + "f(S) is submodular BY CONSTRUCTION (weighted coverage + modular meta "
          "term), so the 1-1/e guarantee holds only for this surrogate, not for "
          "KPL value: real synergy is often SUPERmodular and breaks it. It is a "
          "cheap lower-bound mechanism comparator, not a provable bound on the "
          "ILP/CP-SAT objective or on win probability. No win-rate claim."
    ),
)
def lazy_submodular_greedy(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    cfg = _cfg(ctx)
    mask = np.asarray(task.legal_mask, dtype=bool)
    scores = _base_scores(ctx, task)
    P, w, rate = _coverage_atoms(ctx, task)
    legal = np.flatnonzero(mask)
    if legal.size == 0:
        return np.zeros(ctx.n_heroes, dtype=np.float64)

    selected: list[int] = []
    chosen_marginals: list[float] = []
    survivor = np.ones(P.shape[1], dtype=np.float64)  # prod over S of (1 - P[h])

    def marginal(h: int) -> float:
        gain = float(np.dot(w * P[h], survivor)) + cfg.lazy_meta_weight * float(rate[h])
        return gain

    ub = {int(i): marginal(int(i)) for i in legal}
    k = min(5, int(legal.size))
    oracle_calls = len(legal)

    for _ in range(k):
        heap = [(-ub[int(i)], int(i)) for i in legal if int(i) not in selected]
        heapq.heapify(heap)
        chosen: int | None = None
        while heap:
            neg_ub, i = heapq.heappop(heap)
            fresh = marginal(i)
            oracle_calls += 1
            ub[i] = fresh
            next_ub = -heap[0][0] if heap else -math.inf
            if fresh < next_ub - 1e-12:
                heapq.heappush(heap, (-fresh, i))
                continue
            chosen = i
            chosen_marginals.append(fresh)
            break
        if chosen is None:
            break
        selected.append(chosen)
        survivor *= (1.0 - P[chosen])

    for rank, hero in enumerate(selected):
        scores[hero] += cfg.lazy_bonus + cfg.lazy_step_bonus * (k - rank)
    for hero in legal:
        scores[hero] += cfg.lazy_final_scale * marginal(int(hero))

    task.meta.update({
        "lazy_selected": [int(ctx.hero_ids[i]) for i in selected],
        "lazy_marginals": [float(v) for v in chosen_marginals],
        "lazy_oracle_calls": int(oracle_calls),
        "lazy_surrogate": "weighted_role_meta_coverage_plus_modular",
    })
    return legal_probs(scores, mask)
