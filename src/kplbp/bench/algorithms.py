"""Extensible registry of legal-action scorers for the BP benchmark.

Contract
--------
An algorithm is a plain function ``(task: DecisionTask, ctx: AlgorithmContext)
-> np.ndarray`` returning a probability vector of length ``n_heroes`` with

* zero mass on illegal actions (the environment's ``legal_mask`` is respected),
* positive mass summing to one on legal actions.

Top-k, NLL, Brier and entropy are then well defined for *every* registered
algorithm.  Registration is a one-line decorator, so adding an algorithm never
requires touching the runner or any other file.

Reuse / surrogate status
------------------------
* ``ilp_lineup`` calls the project's real :func:`kplbp.optimizer.optimize_lineup`
  (balanced P0 ILP) on pick decisions, with a node budget; on ban decisions it
  degenerates to the meta-ban prior (an ILP does not score bans).
* ``series_dp_marginal`` calls the real :func:`kplbp.env.series_value.game_marginal`
  dynamic program; the per-game win probability fed into it is a transparent
  proxy, NOT a trained value model (the value track has no positive evidence).
* ``coach_imitation_surrogate`` is explicitly **NOT the deployed selector**.
  The real ``SelectorAssist`` needs a configured ``SeqBlendRuntime`` + v9
  ensemble + frozen selector checkpoints + capability/91m/player auxiliary
  assets and has documented offline/serve skew; wiring it without editing
  existing files or retraining is not feasible inside the benchmark's time
  budget.  The surrogate is a smoothed conditional-frequency imitation model
  with role-complement features, labelled ``surrogate=True`` everywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np
import pandas as pd

from kplbp.bench.tasks import DecisionTask, TaskBuilder, meta_prior_vector

AlgorithmFn = Callable[["DecisionTask", "AlgorithmContext"], np.ndarray]


class Algorithm(Protocol):
    """Structural type for a registered scorer."""

    def __call__(self, task: DecisionTask, ctx: "AlgorithmContext") -> np.ndarray: ...


@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    description: str
    fn: AlgorithmFn
    surrogate: bool = False
    reused_asset: str = ""
    caveats: str = ""


_REGISTRY: dict[str, AlgorithmSpec] = {}


def register(
    name: str, *, description: str, surrogate: bool = False,
    reused_asset: str = "", caveats: str = "",
) -> Callable[[AlgorithmFn], AlgorithmFn]:
    """Register a scorer. Use ``@register("name", description=...)``."""
    def deco(fn: AlgorithmFn) -> AlgorithmFn:
        if name in _REGISTRY:
            raise ValueError(f"algorithm {name!r} already registered")
        _REGISTRY[name] = AlgorithmSpec(name, description, fn, surrogate, reused_asset, caveats)
        return fn
    return deco


def registry() -> dict[str, AlgorithmSpec]:
    """Copy of the current registry (safe to iterate while registering more)."""
    return dict(_REGISTRY)


def run_algorithm(name: str, task: DecisionTask, ctx: "AlgorithmContext") -> np.ndarray:
    if name not in _REGISTRY:
        raise KeyError(f"unknown algorithm {name!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[name].fn(task, ctx)


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def legal_probs(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Softmax over the legal subset; illegal entries are exactly zero."""
    scores = np.asarray(scores, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros(scores.shape, dtype=np.float64)
    if not mask.any():
        return out
    sub = np.nan_to_num(scores[mask], nan=0.0, posinf=1e6, neginf=-1e6)
    peak = float(sub.max())
    if not math.isfinite(peak):
        out[mask] = 1.0 / mask.sum()
        return out
    exp = np.exp(sub - peak)
    total = float(exp.sum())
    if total <= 0 or not math.isfinite(total):
        out[mask] = 1.0 / mask.sum()
    else:
        out[mask] = exp / total
    return out


@dataclass
class AlgorithmContext:
    """Immutable-ish assets shared by all algorithms in one benchmark run."""

    table: Any  # HeroTable (typed loosely to allow synthetic tables)
    hero_ids: tuple[int, ...]
    builder: TaskBuilder | None = None
    train_cutoff: str = "2026-09-01"
    recent_window_days: int = 60
    ilp_node_limit: int = 200
    _pick_cube: np.ndarray | None = field(default=None, init=False, repr=False)
    _ban_cube: np.ndarray | None = field(default=None, init=False, repr=False)
    _cube_dates: list[str] = field(default_factory=list, init=False, repr=False)
    _imitation: np.ndarray | None = field(default=None, init=False, repr=False)
    _meta_cache: dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False)

    @property
    def n_heroes(self) -> int:
        return len(self.hero_ids)

    def _ensure_cubes(self) -> None:
        if self._pick_cube is not None or self.builder is None:
            return
        self._pick_cube, self._ban_cube, self._cube_dates = self.builder.frequency_cube()

    def window_counts(self, as_of_date: str, phase: str) -> np.ndarray:
        """Raw counts in the half-open interval [as_of-window, as_of).

        Only the supplied game builder contributes.  In particular, this method
        never reads the full-corpus pick/ban rates in ``table``: a decision on
        ``as_of_date`` must be invariant to every game on or after that date.
        """
        self._ensure_cubes()
        if self._pick_cube is None or self._ban_cube is None:
            # Synthetic tasks have no historical builder.  A zero count is the
            # only safe fallback: it must not borrow a full-corpus rate.
            return np.zeros(self.n_heroes, dtype=np.float64)
        d = str(as_of_date)[:10]
        lo_date = (pd.Timestamp(d) - pd.Timedelta(days=self.recent_window_days)).strftime("%Y-%m-%d")
        dates = np.asarray(self._cube_dates, dtype=str)
        hi = int(np.searchsorted(dates, d, side="left"))
        lo = int(np.searchsorted(dates, lo_date, side="left"))
        cube = self._pick_cube if phase == "pick" else self._ban_cube
        return np.maximum(cube[hi] - cube[lo], 0.0)

    def lagged_meta(self, as_of_date: str) -> np.ndarray:
        key = str(as_of_date)[:10]
        if key not in self._meta_cache:
            vec, _ = meta_prior_vector(self.hero_ids, key)
            self._meta_cache[key] = vec
        return self._meta_cache[key]

    def _ensure_imitation(self) -> None:
        """Smoothed frequency table P(hero | phase, side, game bucket)."""
        if self._imitation is not None:
            return
        # (phase 0=ban/1=pick, side 0=blue/1=red, game bucket 0..7, hero)
        counts = np.zeros((2, 2, 8, self.n_heroes), dtype=np.float64)
        pos = {int(h): i for i, h in enumerate(self.hero_ids)}
        if self.builder is not None:
            games = self.builder.games
            games = games[games["date_str"] < self.train_cutoff]
            for row in games.itertuples(index=False):
                gb = min(7, max(1, int(row.game_no))) - 1
                for col, ph, side in (
                    ("picks_blue", 1, 0), ("picks_red", 1, 1),
                    ("bans_blue", 0, 0), ("bans_red", 0, 1),
                ):
                    for hid in getattr(row, col) if hasattr(row, col) else []:
                        j = pos.get(int(hid))
                        if j is not None:
                            counts[ph, side, gb, j] += 1.0
        self._imitation = counts

    def imitation_scores(self, task: DecisionTask) -> np.ndarray:
        self._ensure_imitation()
        assert self._imitation is not None
        counts = self._imitation
        ph = 0 if task.phase == "ban" else 1
        side = 0 if task.side == "blue" else 1
        gb = min(7, max(1, task.game_index)) - 1
        base = np.asarray(
            self.table.meta_ban_rate if ph == 0 else self.table.meta_pick_rate, dtype=np.float64,
        )
        alpha = 25.0
        prior = np.clip(base, 1e-4, 1.0)
        cond = (counts[ph, side, gb] + alpha * prior) / (counts[ph, side, gb].sum() + alpha)
        scores = np.log(np.clip(cond, 1e-9, 1.0))
        # Role complement: prefer a role the acting side has not filled yet.
        if ph == 1:
            state = task.state
            own = [int(h) for h in state.picks(task.side)]
            roles = np.asarray(self.table.role_onehot, dtype=np.float64)
            role_idx = np.argmax(roles, axis=1)
            pos = {int(x): i for i, x in enumerate(self.hero_ids)}
            have = np.zeros(roles.shape[1], dtype=np.float64)
            for h in own:
                j = pos.get(h)
                if j is not None:
                    have[role_idx[j]] += 1.0
            scores += 0.30 * (1.0 / (1.0 + have[role_idx]))
        scores += 0.25 * self.lagged_meta(task.as_of_date)
        return np.nan_to_num(scores, nan=0.0)

    def proxy_game_win(self, own: list[int], opp: list[int], side: str,
                       score_diff_blue: float = 0.0) -> float:
        """Transparent lineup proxy p(blue wins); NOT a trained value model."""
        meta = np.asarray(self.table.meta_pick_rate, dtype=np.float64)
        pos = {int(h): i for i, h in enumerate(self.hero_ids)}

        def strength(heroes: list[int]) -> float:
            idx = [pos[int(h)] for h in heroes if int(h) in pos]
            return float(np.mean(meta[idx])) if idx else 0.35

        blue, red = (own, opp) if side == "blue" else (opp, own)
        diff = 3.0 * (strength(blue) - strength(red)) + 0.08 * score_diff_blue
        return float(1.0 / (1.0 + math.exp(-diff)))

    def greedy_lineup(self, scores: np.ndarray, mask: np.ndarray) -> set[int]:
        """Cheap role-aware fallback when the exact ILP is unavailable."""
        n = min(5, int(mask.sum()))
        chosen: set[int] = set()
        roles = np.asarray(self.table.role_onehot, dtype=np.float64)
        role_idx = np.argmax(roles, axis=1)
        used_roles: set[int] = set()
        for idx in np.argsort(-np.where(mask, scores, -np.inf)):
            r = int(role_idx[idx])
            if r in used_roles:
                continue
            chosen.add(int(idx))
            used_roles.add(r)
            if len(chosen) == n:
                break
        for idx in np.argsort(-np.where(mask, scores, -np.inf)):
            if len(chosen) >= n:
                break
            chosen.add(int(idx))
        return chosen


# ---------------------------------------------------------------------------
# registered algorithms
# ---------------------------------------------------------------------------


@register("uniform_legal", description="Uniform distribution over the legal action set")
def uniform_legal(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return legal_probs(np.ones(ctx.n_heroes), task.legal_mask)


@register(
    "meta_prior",
    description="Hero-table pick/ban rate prior, normalised over legal actions",
    reused_asset="data/processed/heroes.parquet via HeroTable",
)
def meta_prior(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    base = ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate
    scores = np.asarray(base, dtype=np.float64) + 1e-3
    return legal_probs(scores, task.legal_mask)


@register(
    "meta_prior_lagged_91m",
    description="91m meta log-odds snapshot with mandatory >=2-day as-of lag",
    reused_asset="data/processed/91m/meta_prior.npz",
    caveats="Snapshot is lagged 2 days to avoid same-day result leakage (research_conclusions §1).",
)
def meta_prior_lagged(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    scores = np.clip(ctx.lagged_meta(task.as_of_date), -3.0, 3.0) + 3.1
    return legal_probs(scores, task.legal_mask)


@register(
    "recent_window_prior",
    description="Laplace-smoothed frequency prior over [as_of-window, as_of)",
    reused_asset="data/processed/games.parquet (window counts only)",
    caveats=(
        "Add-one (Laplace) smoothing to raw window counts only; no full-corpus "
        "hero-table rates or same-day games are read. Window default: 60 days."
    ),
)
def recent_window_prior(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    counts = np.maximum(ctx.window_counts(task.as_of_date, task.phase), 0.0)
    # Laplace (+1) smoothing, followed by a log transform for the common
    # softmax scorer.  The prior mass comes exclusively from the strictly
    # historical window; ctx.table's full-corpus rates must never enter here.
    scores = np.log1p(counts)
    return legal_probs(scores, task.legal_mask)


@register(
    "coach_imitation_surrogate",
    description="Lightweight conditional-frequency imitation surrogate (NOT the deployed selector)",
    surrogate=True,
    reused_asset="none (surrogate; SelectorAssist not wired)",
    caveats=(
        "Not the deploy model. No listwise selector MLP, no player/relation/style features, "
        "no temperature fit. Use only as a transparent imitation reference."
    ),
)
def coach_imitation_surrogate(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return legal_probs(ctx.imitation_scores(task), task.legal_mask)


@register(
    "ilp_lineup",
    description="Lineup ILP (pick steps; ban steps fall back to meta-ban prior)",
    reused_asset="src/kplbp/optimizer.py :: optimize_lineup (P0, node budget 200)",
    caveats=(
        "Coefficients are descriptive meta rates, not causal value. Bans have no ILP score; "
        "synthetic hero tables without lane archetypes use a documented greedy fallback."
    ),
)
def ilp_lineup(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    base = np.asarray(
        ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate,
        dtype=np.float64,
    )
    scores = base + 1e-3
    if task.phase == "pick":
        try:
            from kplbp.optimizer import optimize_lineup

            names = [str(n) for n in ctx.table.names]
            if len(set(names)) != len(names):
                raise ValueError("non-unique hero names")
            coefficients = {n: 10.0 * float(s) for n, s in zip(names, base)}
            state = task.state
            in_draft = set(state.picks("blue")) | set(state.picks("red"))
            bans_fn = getattr(state, "bans", None)
            if bans_fn is not None:
                in_draft |= set(bans_fn("blue")) | set(bans_fn("red"))
            banned_names = {names[i] for i, hid in enumerate(ctx.hero_ids) if hid in in_draft}
            unavailable = {
                names[i] for i, hid in enumerate(ctx.hero_ids)
                if hid in (set(getattr(state, "blue_used", set())) | set(getattr(state, "red_used", set())))
            }
            solution = optimize_lineup(
                coefficients, banned=banned_names, unavailable=unavailable,
                node_limit=ctx.ilp_node_limit,
            )
            picked = {row["hero"] for row in solution.get("picks", [])}
            if solution.get("status") != "optimal" or not picked:
                raise ValueError(f"ILP status={solution.get('status')}")
            for i, name in enumerate(names):
                if name in picked:
                    scores[i] += 4.0
            task.meta["ilp_status"] = solution.get("status")
        except Exception as exc:  # greedy fallback; recorded in the manifest
            picked = ctx.greedy_lineup(scores, task.legal_mask)
            for i in picked:
                scores[i] += 4.0
            task.meta["ilp_status"] = f"greedy_fallback:{type(exc).__name__}"
    return legal_probs(scores, task.legal_mask)


@register(
    "series_dp_marginal",
    description="Series-win-probability marginal of each action (proxy per-game p)",
    reused_asset="src/kplbp/env/series_value.py :: game_marginal / series_win_prob",
    caveats=(
        "The DP is exact; the per-game p is a transparent meta-rate proxy, not a trained "
        "win-rate model (best reported AUC ~0.61). No positive value/search claim."
    ),
)
def series_dp_marginal(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    from kplbp.env.series_value import game_marginal

    state = task.state
    own = [int(h) for h in state.picks(task.side)]
    opp_side = "red" if task.side == "blue" else "blue"
    opp = [int(h) for h in state.picks(opp_side)]
    base = np.asarray(
        ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate,
        dtype=np.float64,
    )
    scores = base + 1e-3
    wins_needed = max(2, int(task.bo) // 2 + 1)
    s_blue = int(getattr(state, "series_score_blue", 0) or 0)
    s_red = int(getattr(state, "series_score_red", 0) or 0)

    for i in np.flatnonzero(task.legal_mask):
        hid = int(ctx.hero_ids[i])
        if task.phase == "pick":
            p_next = ctx.proxy_game_win(own + [hid], opp, task.side, s_blue - s_red)
            need_a = wins_needed - s_blue
            need_b = wins_needed - s_red
            n_ps = max(1, need_a + need_b - 1)
            ps = [p_next] + [0.5] * (n_ps - 1)
            marginal = game_marginal(ps, wins_needed, (s_blue, s_red))
            scores[i] += 6.0 * float(marginal)
        else:
            # Ban value = denial: how much the opponent's proxy improves if they
            # were allowed to take this hero. No series DP is meaningful here.
            p_with = ctx.proxy_game_win(own, opp + [hid], task.side, s_blue - s_red)
            p_without = ctx.proxy_game_win(own, opp, task.side, s_blue - s_red)
            scores[i] += 4.0 * max(0.0, p_without - p_with)
    return legal_probs(scores, task.legal_mask)
