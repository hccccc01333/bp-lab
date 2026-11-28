"""Bradley--Terry--Luce hero-strength *value input* for the KPL BP benchmark.

Read ``docs/prereg_btl_value_input.md`` first.  This module adds one fitted
input (historical-win-derived beta_h) and three registered scorers; it does
**not** change any existing runner, task builder, solver or scorer.  The runner
must import this module explicitly to populate the registry::

    import kplbp.bench.algo_btl  # noqa: F401 -- registers the three scorers

Honesty / scope
---------------
* beta_h is a **correlational** strength coefficient learned from logged wins
  with team effects partialled out.  It is not a causal pick value, not a
  calibrated win-rate model, and not the deployed selector.  All three
  scorers are labelled ``surrogate=True`` where they use beta as a value.
* ``btl_lineup`` is a controlled *coefficient-source* swap on pick steps only:
  ban steps deliberately fall back to the same meta-ban prior as
  ``ilp_lineup`` (an ILP does not score bans).  It is therefore not a pure
  controlled swap on ban steps.
* ``btl_one_step`` uses the deterministic BTL win probability as its advantage
  instead of a trained Q; the proxy-value caveat applies verbatim.

Determinism: one L-BFGS fit on date-sorted rows with fixed tolerances and a
fixed seed; no RNG anywhere in the scorers.  CPU only.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression

from kplbp.bench.algorithms import AlgorithmContext, legal_probs, register
from kplbp.bench.tasks import DecisionTask

__all__ = [
    "btl_hero_strength",
    "btl_lineup",
    "btl_one_step",
    "fit_btl",
    "btl_diagnostics",
]

# --- fit constants (all fixed, all pre-registered or documented) ------------
_BTL_HALF_LIFE_DAYS = 120.0     # sample weight = 0.5 ** (age_days / 120)
_BTL_SNAPSHOT_LAG_DAYS = 2      # 91m-style lag, reports/research_conclusions §1
_BTL_C = 1.0                    # sklearn inverse L2 strength: min 0.5||w||^2 + C*loss
_BTL_MAX_ITER = 500
_BTL_TOL = 1e-8
_BTL_SEED = 0

# --- scorer constants -------------------------------------------------------
_BTL_PRIOR_MIX = 0.5            # weight on BTL in the log-prob prior blend
_BTL_ONE_STEP_LAMBDA_FLOOR = 0.10  # same floor as algo_search.one_step_rosmo
_BTL_EPS = 1e-12

_FIT_CACHE_ATTR = "_btl_fit_cache"

_BTL_CAVEAT = (
    "beta_h is a correlational strength coefficient fitted from logged wins with team "
    "effects partialled out; not a causal value, not a calibrated win-rate model, not the "
    "deployed selector, and not evidence of any online gain. Agreement with reconstructed "
    "coach actions is the only metric."
)


# ---------------------------------------------------------------------------
# fit: one regularized Bradley--Terry logistic regression per AlgorithmContext
# ---------------------------------------------------------------------------


def _cutoff(ctx: AlgorithmContext, task: DecisionTask | None) -> str:
    """min(train_cutoff, as_of_date - 2d), both truncated to YYYY-MM-DD."""
    train = str(getattr(ctx, "train_cutoff", "2026-09-01"))[:10]
    if task is None:
        return train
    as_of = str(task.as_of_date)[:10]
    lagged = (pd.Timestamp(as_of) - pd.Timedelta(days=_BTL_SNAPSHOT_LAG_DAYS)).strftime("%Y-%m-%d")
    return min(train, lagged)


def _hero_list(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    try:
        return [int(x) for x in value]
    except (TypeError, ValueError):
        return []


def fit_btl(ctx: AlgorithmContext, task: DecisionTask | None = None) -> dict[str, Any]:
    """Fit beta_h once per (ctx, cutoff); return a diagnostics dict.

    Design (one row per historical game, strictly before ``cutoff``):

        logit P(team1 wins) = (theta_team1 - theta_team2)
                            + sum_h beta_h*[h in team1 picks]
                            - sum_h beta_h*[h in team2 picks]
                            + gamma * side + intercept,

    where ``side = +1`` when team1 is blue and ``-1`` when team1 is red.
    Team dummies, hero columns, the side column and an explicit intercept
    column are all in one sparse design matrix; ``fit_intercept=False`` so the
    L2 penalty applies uniformly to every coefficient.  sklearn minimizes
    ``0.5||w||^2 + C * sum_i s_i * log(1+exp(-y_i x_i.w))`` with
    ``C = 1.0`` and ``s_i = 0.5 ** (age_days_i / 120)``, age measured from the
    cutoff date.  Rows are date-sorted; L-BFGS with fixed tol/max_iter/seed.
    """
    cutoff = _cutoff(ctx, task)
    hero_ids = tuple(int(h) for h in ctx.hero_ids)
    cached = getattr(ctx, _FIT_CACHE_ATTR, None)
    if (
        isinstance(cached, dict)
        and cached.get("cutoff") == cutoff
        and cached.get("hero_ids") == hero_ids
    ):
        return cached

    n_heroes = len(hero_ids)
    beta = np.zeros(n_heroes, dtype=np.float64)
    diag: dict[str, Any] = {
        "status": "unavailable",
        "cutoff": cutoff,
        "n_games": 0,
        "n_teams": 0,
        "n_heroes": n_heroes,
        "beta": beta,
        "side_coef": 0.0,
        "intercept": 0.0,
        "weight_sum": 0.0,
        "fit_seconds": 0.0,
        "n_iter": 0,
        "hero_ids": hero_ids,
        "n_fits": int(cached.get("n_fits", 0)) + 1 if isinstance(cached, dict) else 1,
    }
    t0 = time.perf_counter()

    games = getattr(ctx.builder, "games", None)
    required = {
        "date_str", "team1_id", "team2_id", "team1_win", "blue_is_team1",
        "picks_blue", "picks_red",
    }
    if games is not None and required.issubset(set(games.columns)):
        g = games[games["date_str"].astype(str).str[:10] < cutoff].copy()
        g = g[g["team1_win"].notna()]
        if not g.empty:
            g = g.sort_values(
                ["date_str", "match_id", "game_no", "game_index"],
                kind="stable",
            ) if {"match_id", "game_no", "game_index"}.issubset(g.columns) else g.sort_values(
                ["date_str"], kind="stable"
            )
            pos = {h: i for i, h in enumerate(hero_ids)}
            teams = sorted(set(g["team1_id"].astype(str)) | set(g["team2_id"].astype(str)))
            tpos = {t: i for i, t in enumerate(teams)}
            n_teams = len(teams)
            cut_ts = pd.Timestamp(cutoff)
            rows: list[int] = []
            cols: list[int] = []
            vals: list[float] = []
            y: list[int] = []
            sw: list[float] = []

            for row in g.itertuples(index=False):
                t1 = tpos.get(str(row.team1_id))
                t2 = tpos.get(str(row.team2_id))
                if t1 is None or t2 is None or t1 == t2:
                    continue
                blue_first = bool(row.blue_is_team1)
                picks1 = _hero_list(row.picks_blue if blue_first else row.picks_red)
                picks2 = _hero_list(row.picks_red if blue_first else row.picks_blue)
                if len(picks1) != 5 or len(picks2) != 5:
                    continue
                r = len(y)
                rows.append(r); cols.append(t1); vals.append(1.0)
                rows.append(r); cols.append(t2); vals.append(-1.0)
                for h in picks1:
                    j = pos.get(h)
                    if j is not None:
                        rows.append(r); cols.append(n_teams + j); vals.append(1.0)
                for h in picks2:
                    j = pos.get(h)
                    if j is not None:
                        rows.append(r); cols.append(n_teams + j); vals.append(-1.0)
                rows.append(r); cols.append(n_teams + n_heroes)
                vals.append(1.0 if blue_first else -1.0)          # gamma * side
                rows.append(r); cols.append(n_teams + n_heroes + 1)
                vals.append(1.0)                                  # intercept column
                y.append(int(bool(row.team1_win)))
                age = (cut_ts - pd.Timestamp(str(row.date_str)[:10])).days
                sw.append(float(0.5 ** (max(0, age) / _BTL_HALF_LIFE_DAYS)))

            if y:
                n_feat = n_teams + n_heroes + 2
                X = coo_matrix(
                    (vals, (rows, cols)), shape=(len(y), n_feat), dtype=np.float64
                ).tocsr()
                yy = np.asarray(y, dtype=np.float64)
                wts = np.asarray(sw, dtype=np.float64)
                try:
                    model = LogisticRegression(
                        C=_BTL_C, solver="lbfgs", fit_intercept=False,
                        max_iter=_BTL_MAX_ITER, tol=_BTL_TOL, random_state=_BTL_SEED,
                    )
                    model.fit(X, yy, sample_weight=wts)
                    coef = np.asarray(model.coef_[0], dtype=np.float64)
                    beta = np.nan_to_num(
                        coef[n_teams:n_teams + n_heroes], nan=0.0, posinf=1e6, neginf=-1e6
                    ).copy()
                    diag.update({
                        "status": "fitted", "n_games": int(len(y)), "n_teams": int(n_teams),
                        "beta": beta,
                        "side_coef": float(coef[n_teams + n_heroes]),
                        "intercept": float(coef[n_teams + n_heroes + 1]),
                        "weight_sum": float(wts.sum()),
                        "n_iter": int(np.asarray(model.n_iter_).ravel()[0]),
                    })
                except Exception as exc:  # pragma: no cover - defensive asset fallback
                    diag["status"] = f"fit_error:{type(exc).__name__}"

    diag["fit_seconds"] = float(time.perf_counter() - t0)
    setattr(ctx, _FIT_CACHE_ATTR, diag)
    return diag


def btl_diagnostics(ctx: AlgorithmContext, task: DecisionTask | None = None) -> dict[str, Any]:
    """Read-only summary of the fitted BTL model (no arrays in the return)."""
    d = fit_btl(ctx, task)
    b = np.asarray(d["beta"], dtype=np.float64)
    return {
        "status": d["status"], "cutoff": d["cutoff"], "n_games": d["n_games"],
        "n_teams": d["n_teams"], "n_heroes": d["n_heroes"],
        "beta_min": float(b.min()) if b.size else 0.0,
        "beta_max": float(b.max()) if b.size else 0.0,
        "beta_mean": float(b.mean()) if b.size else 0.0,
        "beta_std": float(b.std()) if b.size else 0.0,
        "side_coef": float(d["side_coef"]), "intercept": float(d["intercept"]),
        "weight_sum": float(d["weight_sum"]), "fit_seconds": float(d["fit_seconds"]),
        "n_iter": int(d["n_iter"]), "n_fits": int(d["n_fits"]),
    }


# ---------------------------------------------------------------------------
# shared deterministic helpers
# ---------------------------------------------------------------------------


def _softmax_log(values: np.ndarray) -> np.ndarray:
    """Log-softmax over the full hero vector (finite, stable)."""
    v = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0,
                      posinf=1e6, neginf=-1e6)
    return v - logsumexp(v)


def _recent_log_prior(ctx: AlgorithmContext, task: DecisionTask) -> np.ndarray:
    """Normalized log recent-window prior, phase-aware, strictly before as_of."""
    counts = ctx.window_counts(task.as_of_date, task.phase)
    base = np.asarray(
        ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate,
        dtype=np.float64,
    )
    scores = np.log1p(np.maximum(counts, 0.0)) + 0.5 * np.log(np.clip(base, 1e-4, 1.0))
    return _softmax_log(scores)


def _behaviour_prior(ctx: AlgorithmContext, task: DecisionTask) -> np.ndarray:
    """Mirrors algo_search._policy_prior: sqrt-window-count x meta, legal only."""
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


def _sigmoid(x: float) -> float:
    x = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def _btl_p_win(
    beta: np.ndarray, gamma: float, pos: dict[int, int],
    own: list[int], opp: list[int], side: str,
) -> float:
    """sigma(sum beta own - sum beta opp) in the *acting side's* orientation."""
    def strength(heroes: list[int]) -> float:
        return float(sum(beta[pos[h]] for h in heroes if int(h) in pos))

    blue, red = (own, opp) if side == "blue" else (opp, own)
    logit_blue = strength(blue) - strength(red) + gamma
    return _sigmoid(logit_blue if side == "blue" else -logit_blue)


def _minmax01(values: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0, 1]; constant/degenerate vectors -> 0.5."""
    v = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0,
                      posinf=1e6, neginf=-1e6)
    if v.size == 0:
        return v
    lo, hi = float(v.min()), float(v.max())
    if not math.isfinite(lo) or not math.isfinite(hi) or hi - lo < _BTL_EPS:
        return np.full(v.shape, 0.5, dtype=np.float64)
    return (v - lo) / (hi - lo)


def _public_picks(task: DecisionTask) -> tuple[list[int], list[int]]:
    """Own picks and *public* opponent picks (hidden under non-full modes)."""
    side = task.side
    opp = "red" if side == "blue" else "blue"
    own = [int(h) for h in task.state.picks(side)]
    hidden = task.spec.info_mode != "full"
    opp_picks = [] if hidden else [int(h) for h in task.state.picks(opp)]
    return own, opp_picks


def _record_fit(task: DecisionTask, diag: dict[str, Any]) -> None:
    task.meta["btl_cutoff"] = diag["cutoff"]
    task.meta["btl_fit_status"] = diag["status"]
    task.meta["btl_n_fit_games"] = int(diag["n_games"])


# ---------------------------------------------------------------------------
# registered scorers
# ---------------------------------------------------------------------------


@register(
    "btl_hero_strength",
    description=(
        "BTL win-derived hero strength prior: softmax(beta) for picks, softmax(-beta) "
        "for bans, each blended with the recent-window prior"
    ),
    surrogate=True,
    reused_asset="data/processed/games.parquet (via ctx.builder.games) :: fitted beta_h",
    caveats=_BTL_CAVEAT,
)
def btl_hero_strength(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    diag = fit_btl(ctx, task)
    _record_fit(task, diag)
    beta = np.asarray(diag["beta"], dtype=np.float64)
    signed = beta if task.phase == "pick" else -beta
    scores = _BTL_PRIOR_MIX * _softmax_log(signed) + (1.0 - _BTL_PRIOR_MIX) * _recent_log_prior(ctx, task)
    return legal_probs(scores, task.legal_mask)


@register(
    "btl_lineup",
    description=(
        "Lineup ILP (pick steps; ban steps fall back to the meta-ban prior) with "
        "min-max[0,1]-normalized BTL beta coefficients instead of meta pick rate"
    ),
    surrogate=True,
    reused_asset=(
        "src/kplbp/optimizer.py :: optimize_lineup (P0, node budget 200) + "
        "fitted BTL beta_h"
    ),
    caveats=(
        _BTL_CAVEAT + " Controlled swap on PICK steps only: ban steps use the same "
        "meta-ban prior as ilp_lineup, so this is not a pure controlled swap on ban steps. "
        "Synthetic hero tables without lane archetypes use the same documented greedy fallback."
    ),
)
def btl_lineup(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    diag = fit_btl(ctx, task)
    _record_fit(task, diag)
    # Pick coefficients are the fitted strength; ban rows reproduce ilp_lineup
    # exactly (the ILP does not score bans).
    base = np.asarray(
        ctx.table.meta_ban_rate if task.phase == "ban" else _minmax01(diag["beta"]),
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
    "btl_one_step",
    description=(
        "Deterministic one-step exponential tilt of the recent-window behaviour prior "
        "by a BTL win-probability advantage (one evaluation per legal action)"
    ),
    surrogate=True,
    reused_asset="fitted BTL beta_h (data/processed/games.parquet via ctx.builder.games)",
    caveats=(
        _BTL_CAVEAT + " The advantage is a single proxy value sigma(sum beta own - sum beta opp), "
        "not a learned/credible Q and not an OPE estimate; no multi-step rollout, no sim budget. "
        "No search-guarantee transfer from ROSMO (arXiv:2210.05980, an Atari result)."
    ),
)
def btl_one_step(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    diag = fit_btl(ctx, task)
    _record_fit(task, diag)
    beta = np.asarray(diag["beta"], dtype=np.float64)
    gamma = float(diag["side_coef"])
    pos = {int(h): i for i, h in enumerate(ctx.hero_ids)}
    mask = np.asarray(task.legal_mask, dtype=bool)
    prior = _behaviour_prior(ctx, task)
    own, opp = _public_picks(task)

    advantages = np.zeros(ctx.n_heroes, dtype=np.float64)
    legal = np.flatnonzero(mask)
    for j in legal:
        hid = int(ctx.hero_ids[j])
        p_base = _btl_p_win(beta, gamma, pos, own, opp, task.side)
        if task.phase == "pick":
            p_after = _btl_p_win(beta, gamma, pos, own + [hid], opp, task.side)
            advantages[j] = p_after - p_base
        else:
            # Ban value = denial: how much our win probability improves when the
            # opponent is denied this hero (same sign convention as series_dp_marginal).
            p_if_opp_has = _btl_p_win(beta, gamma, pos, own, opp + [hid], task.side)
            advantages[j] = p_base - p_if_opp_has

    adv = advantages[legal]
    adv = adv - float(adv.mean()) if adv.size else adv
    centered = np.zeros(ctx.n_heroes, dtype=np.float64)
    centered[legal] = adv
    lam = max(_BTL_ONE_STEP_LAMBDA_FLOOR, float(adv.std()) if adv.size else 0.0)
    log_prior = np.log(np.maximum(prior, _BTL_EPS))
    scores = log_prior + centered / lam
    task.meta["btl_one_step_lambda"] = float(lam)
    task.meta["btl_one_step_evals"] = int(len(legal))
    task.meta["p1_search_sims"] = 0
    return legal_probs(scores, task.legal_mask)
