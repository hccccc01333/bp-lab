"""P3 opponent-modeling scorers for the unified KPL BP benchmark.

Registered scorers
------------------
* ``dron_opponent_embed`` -- DRON-style [He et al., arXiv:1609.05559] opponent
  typing: build ``K`` opponent-type embeddings from *team/lineup co-occurrence*
  vectors of historical drafts (deterministic PCA -> k-means, ``K in {2,4,8}``,
  default 4), infer a soft type posterior from the opponent's partial lineup
  observed in the current state, and condition a smoothed conditional-frequency
  policy on that inferred type.
* ``psro_lite_br`` -- one-step best response against an *empirical opponent
  mixture* estimated from logged opponent actions (no online self-play).  A
  transparent proxy payoff (the documented ``ctx.proxy_game_win`` meta-rate
  logistic, or equivalently its conditional log-likelihood) is evaluated by
  brute force over every legal candidate.  O(n_legal^2) numpy work, well under
  1 ms warm.

Both scorers are ``surrogate=True`` mechanism tests.  The caveats string on
every registration contains the required verdict verbatim:

    "MECHANISM TEST ONLY: proxy payoff, opponent types not identifiable
     (Jaccard 0.12, gate AUC 0.53-0.58)"

No win-rate gain is claimed or implied; see ``docs/bench_p3_opponent.md``.

Leakage discipline
------------------
Every fitted asset (team co-occurrence matrix, PCA basis, k-means centroids,
type-conditional counts, empirical opponent mixture) is built **only** from
games dated ``< cutoff`` where

    cutoff = min(ctx.train_cutoff, as_of_date - snapshot_lag_days, "2026-09-01")

with ``snapshot_lag_days >= 2`` (91m snapshot leakage,
reports/research_conclusions_202611.md section 1).  The cutoff is part of the
cache key, so a decision with an earlier as-of date forces a strictly tighter
refit.  Nothing is written to disk; all fitted state is attached to ``ctx``.

Integration note (deliberately NOT done here)
---------------------------------------------
``@register`` runs at import time.  The existing runner lists its optional
algorithm modules explicitly and this file is outside that write scope; one
line is required in the runner (or in ``kplbp.bench.algorithms``) to expose the
scorers to ``registry()`` / ``run_algorithm``::

    import kplbp.bench.algo_opponent  # noqa: F401  -- registers P3 opponent scorers

Verification in ``docs/bench_p3_opponent.md`` imports this module explicitly.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd

from kplbp.bench.algorithms import AlgorithmContext, legal_probs, register
from kplbp.bench.tasks import DecisionTask, TaskBuilder, TaskSpec, lagged_snapshot_date

__all__ = [
    "dron_opponent_embed",
    "psro_lite_br",
    "build_opponent_types",
    "empirical_opponent_mixture",
]

# ---------------------------------------------------------------------------
# shared constants / caveats
# ---------------------------------------------------------------------------

#: Hard ceiling matching the benchmark train window (TaskBuilder.DEFAULT_SPLIT_WINDOWS).
TRAIN_WINDOW_END = "2026-09-01"

#: Required verdict on every registration in this module.
_CAVEAT_HEAD = (
    "MECHANISM TEST ONLY: proxy payoff, opponent types not identifiable "
    "(Jaccard 0.12, gate AUC 0.53-0.58). "
)
_CAVEAT_TAIL = (
    " No win-rate gain is claimed: the payoff is the transparent meta-rate "
    "lineup-strength logistic ctx.proxy_game_win (best per-game signal AUC ~0.61; "
    "value/search track NO-GO, reports/research_conclusions_202611.md), the "
    "'coach action' label is reconstructed from final pick/ban sets, and offline "
    "agreement is not a win-quality estimate. Cluster centroids are identifiable "
    "only up to permutation and the inferred type is a soft posterior, not an "
    "observed coach identity."
)

# DRON hyperparameters (all fixed, none tuned on KPL test data).
VALID_K = (2, 4, 8)
DEFAULT_K = 4
PCA_DIM = 16           # deterministic truncated-SVD embedding width
BAN_WEIGHT = 0.35      # bans contribute less than picks to a lineup vector
KMEANS_ITERS = 25
TYPE_TAU = 0.10        # softmax temperature on cosine(type, centroid)
SMOOTH_ALPHA = 25.0    # prior-pseudocount weight, same order as ctx.imitation_scores
MAX_TRAIN_GAMES = 500  # cap on reconstructed games per fit (CPU budget)

# PSRO-lite hyperparameters.
MIX_ALPHA = 5.0        # meta-prior smoothing of the empirical opponent mixture
BR_BETA = 6.0          # softmax sharpness applied to brute-forced proxy payoff
BR_FLOOR_W = 0.30      # weight of the log meta prior mixed into BR scores
PROG_BUCKETS = 6       # opponent pick/ban progress bucket (0..5)


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------


def _cache(ctx: AlgorithmContext, attr: str) -> dict[Any, Any]:
    store = getattr(ctx, attr, None)
    if store is None:
        store = {}
        setattr(ctx, attr, store)
    return store


def _seed_of(ctx: AlgorithmContext, task: DecisionTask) -> int:
    value = getattr(ctx, "p3_seed", None)
    if value is None:
        value = getattr(task.spec, "seed", 42)
    return int(value)


def _cutoff(ctx: AlgorithmContext, task: DecisionTask) -> str:
    """Leak-free training cutoff: strictly before min(train_cutoff, as_of-2d)."""
    lag = max(2, int(getattr(task.spec, "snapshot_lag_days", 2)))
    safe = lagged_snapshot_date(task.as_of_date, lag)
    return min(str(ctx.train_cutoff)[:10], safe, TRAIN_WINDOW_END)


def _eligible_games(ctx: AlgorithmContext, cutoff: str) -> pd.DataFrame:
    if ctx.builder is None:
        return pd.DataFrame()
    games = ctx.builder.games
    if "date_str" not in games.columns:
        return pd.DataFrame()
    return games[games["date_str"] < cutoff]  # strictly earlier, never same-day


def _pos(ctx: AlgorithmContext) -> dict[int, int]:
    return {int(h): i for i, h in enumerate(ctx.hero_ids)}


def _fallback(task: DecisionTask, ctx: AlgorithmContext, tag: str) -> np.ndarray:
    """Deterministic leak-free prior when no builder / no eligible history."""
    base = ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate
    scores = np.log(np.clip(np.asarray(base, dtype=np.float64), 1e-4, 1.0))
    scores += 0.25 * ctx.lagged_meta(task.as_of_date)
    task.meta[tag] = "fallback:no_builder_or_no_eligible_history"
    return legal_probs(scores, task.legal_mask)


def _game_bucket(game_index: int) -> int:
    return min(7, max(1, int(game_index))) - 1


def _hero_list(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    try:
        return [int(x) for x in value]
    except (TypeError, ValueError):
        return []


# ===========================================================================
# DRON-style opponent-type embeddings
# ===========================================================================


def _lineup_vector(picks: list[int], bans: list[int],
                   pos: dict[int, int], n: int) -> np.ndarray:
    v = np.zeros(n, dtype=np.float64)
    for h in picks:
        j = pos.get(int(h))
        if j is not None:
            v[j] += 1.0
    for h in bans:
        j = pos.get(int(h))
        if j is not None:
            v[j] += BAN_WEIGHT
    return v


def _opponent_vector(state: Any, side: str, pos: dict[int, int], n: int) -> np.ndarray:
    """Co-occurrence vector of the opponent's *partial* lineup in a draft."""
    opp = "red" if side == "blue" else "blue"
    picks = [int(h) for h in state.picks(opp)] if hasattr(state, "picks") else []
    bans = [int(h) for h in state.bans(opp)] if hasattr(state, "bans") else []
    return _lineup_vector(picks, bans, pos, n)


def _team_matrix(games: pd.DataFrame, pos: dict[int, int], n: int) -> np.ndarray:
    """Rows are L2-normalised per-team hero co-occurrence vectors."""
    acc: dict[str, np.ndarray] = {}

    # Iterate rows once; accumulate picks (w=1) and bans (w=BAN_WEIGHT) per team.
    for row in games.itertuples(index=False):
        for team_col, pick_col, ban_col in (
            ("blue_team_id", "picks_blue", "bans_blue"),
            ("red_team_id", "picks_red", "bans_red"),
        ):
            team = getattr(row, team_col, None)
            if team is None:
                continue
            key = str(team)
            vec = acc.get(key)
            if vec is None:
                vec = np.zeros(n, dtype=np.float64)
                acc[key] = vec
            for h in _hero_list(getattr(row, pick_col, None)):
                j = pos.get(int(h))
                if j is not None:
                    vec[j] += 1.0
            for h in _hero_list(getattr(row, ban_col, None)):
                j = pos.get(int(h))
                if j is not None:
                    vec[j] += BAN_WEIGHT

    if not acc:
        return np.zeros((0, n), dtype=np.float64)
    X = np.stack(list(acc.values()))
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-12)


def build_opponent_types(
    games: pd.DataFrame, pos: dict[int, int], n: int, k: int, seed: int,
    *, dim: int = PCA_DIM, iters: int = KMEANS_ITERS,
) -> dict[str, Any]:
    """Deterministic PCA -> k-means on team/lineup co-occurrence vectors.

    Public helper so the construction can be audited/reused without running a
    full benchmark.  Returns ``mean``, ``basis`` (PCA axes), ``centers`` and a
    small ``info`` dict.  Sign of each PCA axis and k-means++ seeding are fixed
    by ``seed``, so repeated calls on identical input are bit-identical.
    """
    X = _team_matrix(games, pos, n)
    k = int(np.clip(k, 2, 8))
    if k not in VALID_K:
        k = DEFAULT_K
    if X.shape[0] < 2:
        # Degenerate history: K isotropic centroids keep the contract shape.
        return {
            "mean": np.zeros(n, dtype=np.float64),
            "basis": np.zeros((min(dim, n), n), dtype=np.float64),
            "centers": np.zeros((k, min(dim, n)), dtype=np.float64),
            "info": {"n_teams": int(X.shape[0]), "degenerate": True},
        }

    mean = X.mean(axis=0)
    Xc = X - mean
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    # Deterministic sign convention: largest-|entry| of each axis is positive.
    for r in range(vt.shape[0]):
        pivot = int(np.argmax(np.abs(vt[r])))
        if vt[r, pivot] < 0.0:
            vt[r] *= -1.0
    d = min(int(dim), vt.shape[0])
    basis = vt[:d]
    Z = Xc @ basis.T

    # k-means++ with a fixed generator; empty clusters get the farthest point.
    rng = np.random.default_rng(seed ^ 0xD20A)
    m = Z.shape[0]
    kk = min(k, m)
    centers = [Z[int(rng.integers(m))]]
    for _ in range(kk - 1):
        dist2 = np.min(((Z[:, None, :] - np.stack(centers)[None, :, :]) ** 2).sum(-1), axis=1)
        total = float(dist2.sum())
        if total <= 1e-15:
            centers.append(Z[int(rng.integers(m))])
        else:
            centers.append(Z[int(rng.choice(m, p=dist2 / total))])
    centers_arr = np.stack(centers)
    labels = np.zeros(m, dtype=np.int64)
    for _ in range(iters):
        dist2 = ((Z[:, None, :] - centers_arr[None, :, :]) ** 2).sum(-1)
        new_labels = np.argmin(dist2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(kk):
            members = Z[labels == c]
            if len(members):
                centers_arr[c] = members.mean(axis=0)
            else:
                far = int(np.argmax(np.min(
                    ((Z[:, None, :] - centers_arr[None, :, :]) ** 2).sum(-1), axis=1,
                )))
                centers_arr[c] = Z[far]

    if kk < k:  # pad (never happens with the real ~80-team corpus)
        pad = np.repeat(centers_arr[-1:], k - kk, axis=0)
        centers_arr = np.concatenate((centers_arr, pad), axis=0)

    return {
        "mean": mean,
        "basis": basis,
        "centers": centers_arr,
        "info": {
            "n_teams": int(m), "k": k, "pca_dim": d, "kmeans_iters": iters,
            "cluster_sizes": [int((labels == c).sum()) for c in range(kk)],
        },
    }


def _type_posterior(v: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    """Soft posterior over K types from a (partial) opponent co-occurrence vector."""
    basis = model["basis"]
    if basis.size == 0:
        return np.full(DEFAULT_K, 1.0 / DEFAULT_K, dtype=np.float64)
    z = (v - model["mean"]) @ basis.T
    centers = model["centers"]
    sim = (z @ centers.T) / np.maximum(
        np.linalg.norm(z) * np.linalg.norm(centers, axis=1), 1e-12,
    )
    if not np.all(np.isfinite(sim)):
        return np.full(centers.shape[0], 1.0 / centers.shape[0], dtype=np.float64)
    q = np.exp((sim - float(sim.max())) / TYPE_TAU)
    total = float(q.sum())
    return q / total if total > 0 else np.full(centers.shape[0], 1.0 / centers.shape[0])


def _type_posterior_batch(V: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    basis = model["basis"]
    centers = model["centers"]
    if basis.size == 0:
        return np.full((V.shape[0], centers.shape[0]), 1.0 / centers.shape[0])
    Z = (V - model["mean"]) @ basis.T
    sim = (Z @ centers.T) / np.maximum(
        np.linalg.norm(Z, axis=1, keepdims=True) * np.linalg.norm(centers, axis=1)[None, :],
        1e-12,
    )
    sim = np.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0)
    q = np.exp((sim - sim.max(axis=1, keepdims=True)) / TYPE_TAU)
    return q / np.maximum(q.sum(axis=1, keepdims=True), 1e-15)


def _build_train_tasks(ctx: AlgorithmContext, games: pd.DataFrame, seed: int) -> list[DecisionTask]:
    """Reconstruct train-split decisions with the benchmark's own builder.

    A shallow copy avoids mutating the builder shared with other algorithms.
    Whole matches are kept so fearless/global-BP reconstruction is identical.
    """
    if ctx.builder is None or len(games) == 0:
        return []
    eligible = games
    if MAX_TRAIN_GAMES > 0 and len(eligible) > MAX_TRAIN_GAMES:
        match_ids = np.asarray(sorted(eligible["match_id"].astype(str).unique()))
        rng = np.random.default_rng(seed ^ 0xE1CE)
        n_pick = min(len(match_ids), max(1, MAX_TRAIN_GAMES // 4))
        chosen = set(str(x) for x in match_ids[rng.choice(len(match_ids), n_pick, replace=False)])
        eligible = eligible[eligible["match_id"].astype(str).isin(chosen)]
    shim = TaskBuilder(games_path=ctx.builder.games_path, heroes_path=ctx.builder.heroes_path)
    shim.games = eligible.copy()
    shim.hero_ids = ctx.builder.hero_ids
    shim._pos = ctx.builder._pos
    shim.table = ctx.builder.table
    shim.data_cutoff = ctx.builder.data_cutoff
    spec = TaskSpec(name="p3-opponent-train", split="train", bo=0, ban_count=0, seed=seed)
    return shim.build(spec).tasks


def _fit_dron(ctx: AlgorithmContext, task: DecisionTask, k: int, seed: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    cutoff = _cutoff(ctx, task)
    games = _eligible_games(ctx, cutoff)
    pos = _pos(ctx)
    n = ctx.n_heroes
    model = build_opponent_types(games, pos, n, k, seed)
    train_tasks = _build_train_tasks(ctx, games, seed)

    counts = np.zeros((k, 2, 2, 8, n), dtype=np.float64)
    if train_tasks:
        V = np.stack([_opponent_vector(t.state, t.side, pos, n) for t in train_tasks])
        Q = _type_posterior_batch(V, model)  # (n_tasks, K)
        ph = np.asarray([0 if t.phase == "ban" else 1 for t in train_tasks], dtype=np.int64)
        side = np.asarray([0 if t.side == "blue" else 1 for t in train_tasks], dtype=np.int64)
        gb = np.asarray([_game_bucket(t.game_index) for t in train_tasks], dtype=np.int64)
        exp = np.asarray([int(t.expert_index) for t in train_tasks], dtype=np.int64)
        for c in range(k):
            np.add.at(counts[c], (ph, side, gb, exp), Q[:, c])

    info = {
        "cutoff": cutoff, "k": k, "seed": seed, "n_games": int(len(games)),
        "n_train_tasks": len(train_tasks), "type_info": model["info"],
        "fit_seconds": round(time.perf_counter() - t0, 3),
    }
    return {"model": model, "counts": counts, "info": info}


def _dron_score(task: DecisionTask, ctx: AlgorithmContext, k: int) -> np.ndarray:
    store = _cache(ctx, "_p3_dron_cache")
    cutoff = _cutoff(ctx, task)
    key = (k, cutoff)
    fitted = store.get(key)
    if fitted is None:
        if _eligible_games(ctx, cutoff).empty:
            return _fallback(task, ctx, "p3_dron_status")
        fitted = _fit_dron(ctx, task, k, _seed_of(ctx, task))
        store[key] = fitted

    pos = _pos(ctx)
    v = _opponent_vector(task.state, task.side, pos, ctx.n_heroes)
    q = _type_posterior(v, fitted["model"])
    q = np.resize(q, k)
    cond = np.einsum("k,kpsgh->psgh", q, fitted["counts"])

    ph = 0 if task.phase == "ban" else 1
    side = 0 if task.side == "blue" else 1
    gb = _game_bucket(task.game_index)
    cnt = cond[ph, side, gb]
    base = np.asarray(
        ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate,
        dtype=np.float64,
    )
    prior = np.clip(base, 1e-4, 1.0)
    proba = (cnt + SMOOTH_ALPHA * prior) / (float(cnt.sum()) + SMOOTH_ALPHA)
    scores = np.log(np.clip(proba, 1e-12, 1.0))
    scores += 0.20 * ctx.lagged_meta(task.as_of_date)
    task.meta.update({
        "p3_dron_status": "fitted",
        "p3_dron_k": int(k),
        "p3_dron_type": int(np.argmax(q)),
        "p3_dron_type_posterior": [float(x) for x in q],
        "p3_dron_cutoff": cutoff,
        "p3_dron_fit_seconds": fitted["info"]["fit_seconds"],
    })
    return legal_probs(scores, task.legal_mask)


@register(
    "dron_opponent_embed",
    description=(
        "DRON-style opponent typing: K={2,4,8} embeddings from team/lineup "
        "co-occurrence (deterministic PCA + k-means), soft inferred-type posterior "
        "conditions a smoothed conditional-frequency policy"
    ),
    surrogate=True,
    reused_asset="ctx.builder.games (train-only, as_of-2d lagged) via TaskBuilder reconstruction",
    caveats=_CAVEAT_HEAD
    + "Opponent types are learned from per-team hero co-occurrence, not observed "
      "coach identities; centroids are permutation-unidentifiable and the soft "
      "posterior is inferred from a partial lineup. K defaults to 4 (override "
      "ctx.p3_dron_k in {2,4,8}). Training uses only games strictly before "
      "min(train_cutoff, as_of-2d, 2026-09-01)." + _CAVEAT_TAIL,
)
def dron_opponent_embed(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    k = int(getattr(ctx, "p3_dron_k", DEFAULT_K))
    if k not in VALID_K:
        k = DEFAULT_K
    return _dron_score(task, ctx, k)


# ===========================================================================
# PSRO-lite one-step best response
# ===========================================================================


def _fit_psro(ctx: AlgorithmContext, cutoff: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    pos = _pos(ctx)
    n = ctx.n_heroes
    # (phase: 0=ban/1=pick, our_side: 0=blue/1=red, game bucket, progress, hero)
    counts = np.zeros((2, 2, 8, PROG_BUCKETS, n), dtype=np.float64)
    games = _eligible_games(ctx, cutoff)
    for row in games.itertuples(index=False):
        gb = _game_bucket(getattr(row, "game_no", 1))
        for our_side, pick_col in (("blue", "picks_red"), ("red", "picks_blue")):
            s = 0 if our_side == "blue" else 1
            picks = _hero_list(getattr(row, pick_col, None))
            for prog, hid in enumerate(picks[:PROG_BUCKETS]):
                j = pos.get(int(hid))
                if j is not None:
                    counts[1, s, gb, prog, j] += 1.0
        for our_side, ban_col in (("blue", "bans_red"), ("red", "bans_blue")):
            s = 0 if our_side == "blue" else 1
            bans = _hero_list(getattr(row, ban_col, None))
            for prog, hid in enumerate(bans[:PROG_BUCKETS]):
                j = pos.get(int(hid))
                if j is not None:
                    counts[0, s, gb, prog, j] += 1.0
    return {
        "counts": counts,
        "info": {
            "cutoff": cutoff, "n_games": int(len(games)),
            "fit_seconds": round(time.perf_counter() - t0, 3),
        },
    }


def empirical_opponent_mixture(
    ctx: AlgorithmContext, task: DecisionTask, fitted: dict[str, Any],
) -> np.ndarray:
    """Renormalised empirical P(opponent's next pick | phase, side, game, progress)."""
    side = 0 if task.side == "blue" else 1
    opp = "red" if task.side == "blue" else "blue"
    state = task.state
    n_picks = len([h for h in state.picks(opp)]) if hasattr(state, "picks") else 0
    prog = min(PROG_BUCKETS - 1, int(n_picks))
    gb = _game_bucket(task.game_index)
    cnt = fitted["counts"][1, side, gb, prog]
    prior = np.clip(np.asarray(ctx.table.meta_pick_rate, dtype=np.float64), 1e-4, 1.0)
    q = (cnt + MIX_ALPHA * prior) / (float(cnt.sum()) + MIX_ALPHA)
    mask = np.asarray(task.legal_mask, dtype=bool)
    q = np.where(mask, q, 0.0)
    total = float(q.sum())
    if total <= 0.0:
        q = mask.astype(np.float64)
        total = float(q.sum())
    return q / total


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _psro_score(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    cutoff = _cutoff(ctx, task)
    store = _cache(ctx, "_p3_psro_cache")
    fitted = store.get(cutoff)
    if fitted is None:
        if _eligible_games(ctx, cutoff).empty:
            return _fallback(task, ctx, "p3_psro_status")
        fitted = _fit_psro(ctx, cutoff)
        store[cutoff] = fitted

    mask = np.asarray(task.legal_mask, dtype=bool)
    legal = np.flatnonzero(mask)
    if legal.size < 2:
        return legal_probs(np.ones(ctx.n_heroes), mask)

    pos = _pos(ctx)
    meta = np.asarray(ctx.table.meta_pick_rate, dtype=np.float64)
    own_side = task.side
    opp_side = "red" if own_side == "blue" else "blue"
    own = [int(h) for h in task.state.picks(own_side)] if hasattr(task.state, "picks") else []
    opp = [int(h) for h in task.state.picks(opp_side)] if hasattr(task.state, "picks") else []
    own_i = [pos[int(h)] for h in own if int(h) in pos]
    opp_i = [pos[int(h)] for h in opp if int(h) in pos]
    own_sum = float(meta[own_i].sum()) if own_i else 0.0
    opp_sum = float(meta[opp_i].sum()) if opp_i else 0.0
    n_own, n_opp = len(own_i), len(opp_i)

    s_blue = float(getattr(task.state, "series_score_blue", 0) or 0)
    s_red = float(getattr(task.state, "series_score_red", 0) or 0)
    diff = float(np.clip(s_blue - s_red, -6.0, 6.0))
    sign = 1.0 if own_side == "blue" else -1.0

    q = empirical_opponent_mixture(ctx, task, fitted)[legal]  # over legal heroes
    h_meta = meta[legal]
    opp_mean = (opp_sum + h_meta) / (n_opp + 1) if n_opp else h_meta
    own_mean = (own_sum + h_meta) / (n_own + 1) if n_own else h_meta

    def our_utility(own_m: np.ndarray, opp_m: np.ndarray) -> np.ndarray:
        """2*p(we win)-1, exactly the algebra of ctx.proxy_game_win."""
        s = 3.0 * (own_m - opp_m) + sign * 0.08 * diff
        return 2.0 * _sigmoid(s) - 1.0

    t_start = time.perf_counter()
    if task.phase == "pick":
        # Brute-force every legal candidate: expected payoff vs empirical mixture.
        u = our_utility(own_mean[:, None], opp_mean[None, :])   # (n_legal, n_legal)
        payoff = u @ q
    else:
        # Ban = denial value against the opponent's next-pick mixture.  If the
        # opponent would take hero h (mass q[h]) and h is banned, they switch to
        # the mixture restricted to the other legal heroes; our expected utility
        # changes by q[h]*(E[u|not h] - u[h]).
        opp_mean_fixed = opp_mean
        own_m_fixed = (own_sum / n_own) if n_own else 0.35
        g = our_utility(
            np.full_like(opp_mean_fixed, own_m_fixed), opp_mean_fixed,
        )
        total = float(q @ g)
        qh, gh = q, g
        den = 1.0 - qh
        g_excl = np.where(den > 1e-9, (total - qh * gh) / np.maximum(den, 1e-9), gh)
        payoff = qh * (g_excl - gh)

    brute_seconds = (time.perf_counter() - t_start) * 1000.0
    prior = np.clip(np.asarray(
        ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate,
        dtype=np.float64,
    ), 1e-4, 1.0)[legal]
    scores = np.full(ctx.n_heroes, -np.inf, dtype=np.float64)
    scores[legal] = BR_BETA * payoff + BR_FLOOR_W * np.log(prior)
    task.meta.update({
        "p3_psro_status": "fitted",
        "p3_psro_payoff": "proxy_game_win_meta_logistic",
        "p3_psro_n_legal": int(legal.size),
        "p3_psro_brute_ms": round(brute_seconds, 4),
        "p3_psro_cutoff": cutoff,
        "p3_psro_fit_seconds": fitted["info"]["fit_seconds"],
        "p3_psro_best_hero": int(legal[int(np.argmax(payoff))]),
    })
    return legal_probs(scores, mask)


@register(
    "psro_lite_br",
    description=(
        "One-step best response (no online self-play) against an empirical opponent "
        "next-action mixture from logged actions; brute-forced transparent proxy payoff"
    ),
    surrogate=True,
    reused_asset="ctx.builder.games (train-only, as_of-2d lagged) + ctx.proxy_game_win algebra",
    caveats=_CAVEAT_HEAD
    + "The opponent mixture is a marginal conditional-frequency estimate "
      "(phase, side, game bucket, draft progress) from logged actions; it is not a "
      "learned opponent policy and no PSRO/self-play equilibrium is computed. "
      "Payoff is the documented proxy_game_win meta-rate logistic, brute-forced "
      "over legal candidates. Training uses only games strictly before "
      "min(train_cutoff, as_of-2d, 2026-09-01)." + _CAVEAT_TAIL,
)
def psro_lite_br(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _psro_score(task, ctx)
