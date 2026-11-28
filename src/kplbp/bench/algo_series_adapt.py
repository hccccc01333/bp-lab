"""S12 series-adaptation scorers for the unified KPL BP benchmark.

Registered scorers
------------------
* ``game_index_prior`` -- smoothed conditional pick/ban frequency conditioned on
  the game-index bucket (1 / 2 / 3 / 4 / 5+), fitted only on games strictly
  before ``cutoff = min(ctx.train_cutoff, as_of_date - 2d)`` and smoothed toward
  the recent-window prior from :meth:`AlgorithmContext.window_counts`.
* ``opp_adapt_prior`` -- starts from the same recent-window log prior, then
  (a) on ban steps, nudges toward heroes the *opponent* used frequently in
  strictly earlier games of the same series, and (b) on pick steps, nudges with
  a deterministic descriptive head-to-head counter lookup built from
  ``data/processed/tyzy_pair_stats.parquet``; if that table is unusable the
  pick adjustment falls back to the game-index conditional-frequency prior.

Both scorers are ``surrogate=True`` mechanism tests.  The mandatory caveat
string is reproduced verbatim on both registrations.  There is no win model and
no win-rate claim anywhere in this module: the pair table's ``win_rate`` column
is a *fixed external descriptive lookup*, centred at 0.5 and shrunk by its
``n_matches`` count, used only to rank candidate counters.  It is not fitted on
benchmark labels and no improvement in match win rate is claimed.

Leakage discipline
------------------
Every fitted asset (game-index count table, per-series opponent usage, pair
lookup) is deterministic and depends only on information available strictly
before the decision: training games use ``date_str < cutoff`` with the >=2-day
snapshot lag; series usage uses ``game_index < task.game_index`` in the same
series (never a future game).  All state is cached on ``ctx`` only, never
written to disk.

Integration note (intentionally not done here)
----------------------------------------------
``@register`` runs at import time.  The runner's explicit optional-module list
is outside the write scope for this task; importing this module once (one line
in the runner or an equivalent import) exposes both scorers to
:func:`kplbp.bench.algorithms.registry` / ``run_algorithm``.  The verification
document imports this module explicitly.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from kplbp.bench.algorithms import AlgorithmContext, legal_probs, register
from kplbp.bench.tasks import DecisionTask, lagged_snapshot_date
from kplbp.paths import PROCESSED_DIR

__all__ = [
    "game_index_prior",
    "opp_adapt_prior",
    "MANDATORY_CAVEAT",
    "game_index_bucket",
    "training_cutoff",
    "fit_game_index_counts",
    "series_opponent_usage",
    "load_pair_counter_table",
]

# ---------------------------------------------------------------------------
# fixed constants (none tuned on KPL test/forward labels)
# ---------------------------------------------------------------------------

#: Game-index buckets are 1, 2, 3, 4 and 5+ (5 buckets, 0-based index below).
N_GAME_BUCKETS = 5

#: Dirichlet-style pseudocount weight pulling conditional counts toward the
#: recent-window prior (same order of magnitude as per-bucket counts).
SMOOTH_ALPHA = 100.0

#: Weight of an opponent's earlier-game *bans* in the "used heroes" frequency
#: relative to their earlier-game picks (picks have weight 1.0).
BAN_USE_WEIGHT = 0.5

#: Maximum log-odds bump on a ban step toward opponent-used heroes.
BAN_BUMP_WEIGHT = 1.2

#: n_matches shrinkage: conf = n_matches / (n_matches + PICK_CONF_PSEUDO).
PICK_CONF_PSEUDO = 500.0

#: tanh scale applied to the centred head-to-head pair statistic.
PICK_PAIR_SCALE = 8.0

#: Maximum log-odds nudge from the counter/pair table on a pick step.
PICK_PAIR_WEIGHT = 1.0

#: Maximum log-odds nudge from the conditional-frequency pick fallback.
PICK_FALLBACK_WEIGHT = 0.8

#: Exact caveat required by the prereg (docs/prereg_s12_series_adaptation.md).
MANDATORY_CAVEAT = (
    "MECHANISM TEST ONLY: descriptive conditional frequency, no win model, "
    "NOT the deployed selector."
)

#: Additional scope note appended to both registrations.
_SCOPE_NOTE = (
    " The tyzy pair table is a fixed external descriptive head-to-head lookup "
    "(win_rate centred at 0.5, shrunk by n_matches), not a fitted win model; "
    "no match win-rate gain is claimed. Coach actions are reconstructed from "
    "final pick/ban sets and agreement with them is not a decision-quality "
    "or win-quality estimate."
)

_PAIR_REQUIRED_COLUMNS = {"hero_id", "other_hero_id", "relation", "win_rate", "n_matches"}


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------


def _cache(ctx: AlgorithmContext, attr: str) -> dict[Any, Any]:
    store = getattr(ctx, attr, None)
    if store is None:
        store = {}
        setattr(ctx, attr, store)
    return store


def _hero_list(value: Any) -> list[int]:
    """Coerce a parquet list cell to ints (mirrors tasks._hero_list)."""
    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    try:
        return [int(x) for x in value]
    except (TypeError, ValueError):
        return []


def game_index_bucket(game_index: int) -> int:
    """0-based bucket for game_index: 1->0, 2->1, 3->2, 4->3, 5+->4."""
    return min(N_GAME_BUCKETS, max(1, int(game_index))) - 1


def training_cutoff(ctx: AlgorithmContext, task: DecisionTask) -> str:
    """Leak-free cutoff: strictly before min(ctx.train_cutoff, as_of - 2d)."""
    lag = max(2, int(getattr(task.spec, "snapshot_lag_days", 2)))
    lagged = lagged_snapshot_date(task.as_of_date, lag)
    return min(str(ctx.train_cutoff)[:10], lagged)


def fit_game_index_counts(ctx: AlgorithmContext, cutoff: str) -> np.ndarray:
    """Counts[phase, bucket, hero] from games with date_str < cutoff.

    ``phase`` is 0=ban, 1=pick.  Both sides are pooled; the conditioning
    variable is the game-index bucket only (per the prereg).  Cached on ctx by
    cutoff so a decision with an earlier cutoff forces a strictly tighter fit.
    """
    store = _cache(ctx, "_s12_game_index_cache")
    if cutoff in store:
        return store[cutoff]
    n = ctx.n_heroes
    counts = np.zeros((2, N_GAME_BUCKETS, n), dtype=np.float64)
    games = getattr(ctx.builder, "games", None)
    if games is not None and "date_str" in games.columns:
        pos = {int(h): i for i, h in enumerate(ctx.hero_ids)}
        eligible = games[games["date_str"].astype(str).str[:10] < cutoff]
        for row in eligible.itertuples(index=False):
            gb = game_index_bucket(getattr(row, "game_no", 1))
            for col, ph in (
                ("picks_blue", 1), ("picks_red", 1),
                ("bans_blue", 0), ("bans_red", 0),
            ):
                for hid in _hero_list(getattr(row, col, None)):
                    j = pos.get(int(hid))
                    if j is not None:
                        counts[ph, gb, j] += 1.0
    store[cutoff] = counts
    return counts


def _recent_prior_probs(task: DecisionTask, ctx: AlgorithmContext,
                        phase: str) -> np.ndarray:
    """Normalised recent-window prior used as Dirichlet smoothing target."""
    counts = ctx.window_counts(task.as_of_date, phase)
    base = np.asarray(
        ctx.table.meta_ban_rate if phase == "ban" else ctx.table.meta_pick_rate,
        dtype=np.float64,
    )
    scores = np.log1p(np.maximum(counts, 0.0)) + 0.5 * np.log(np.clip(base, 1e-4, 1.0))
    scores = np.nan_to_num(scores, nan=0.0, posinf=30.0, neginf=-30.0)
    p = np.exp(np.clip(scores - float(scores.max()), -40.0, 0.0))
    total = float(p.sum())
    if total <= 0 or not np.isfinite(total):
        return np.full(ctx.n_heroes, 1.0 / ctx.n_heroes, dtype=np.float64)
    return p / total


def _game_index_smoothed(task: DecisionTask, ctx: AlgorithmContext,
                         cutoff: str, phase: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (smoothed log-probabilities, raw conditional counts)."""
    counts = fit_game_index_counts(ctx, cutoff)
    ph = 0 if phase == "ban" else 1
    gb = game_index_bucket(task.game_index)
    raw = counts[ph, gb]
    prior = _recent_prior_probs(task, ctx, phase)
    smoothed = (raw + SMOOTH_ALPHA * prior) / (float(raw.sum()) + SMOOTH_ALPHA)
    return np.log(np.clip(smoothed, 1e-12, 1.0)), raw


# ---------------------------------------------------------------------------
# opponent usage in strictly earlier games of the same series
# ---------------------------------------------------------------------------


def series_opponent_usage(
    task: DecisionTask, ctx: AlgorithmContext,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Heroes the opponent used in strictly earlier games of the same series.

    Returns ``(used_freq, pick_freq, detail)`` over ``ctx.hero_ids``:

    * ``pick_freq[h]`` = number of earlier series games where the opponent team
      picked hero ``h`` (this is the fearless/global-BP ``state.used`` pool);
    * ``used_freq[h]`` = ``pick_freq[h] + BAN_USE_WEIGHT * earlier_bans[h]``;
    * ``detail`` records the opponent team id and the data source.

    The opponent team is resolved from the current game's row in
    ``ctx.builder.games`` and sides are re-mapped across games (teams swap).
    Only rows with ``game_index < task.game_index`` in the same series are read,
    so no future game can contribute.  Fallback: ``state.used(opp_side)`` and
    ``state.bans(opp_side)`` when the games table is unavailable.
    """
    cache = _cache(ctx, "_s12_series_usage_cache")
    key = (str(task.series_id), int(task.game_index), str(task.side))
    if key in cache:
        return cache[key]

    n = ctx.n_heroes
    pos = {int(h): i for i, h in enumerate(ctx.hero_ids)}
    used = np.zeros(n, dtype=np.float64)
    picks = np.zeros(n, dtype=np.float64)
    bans = np.zeros(n, dtype=np.float64)
    opp_side = "red" if task.side == "blue" else "blue"
    detail: dict[str, Any] = {
        "opp_side": opp_side, "opp_team": "unknown", "n_earlier_games": 0,
        "source": "none", "fallback_used": False,
    }

    games = getattr(ctx.builder, "games", None)
    needed = {"match_id", "game_no", "blue_team_id", "red_team_id"}
    sub_store = _cache(ctx, "_s12_series_games_cache")
    sid = str(task.series_id)
    if sid not in sub_store:
        sub_store[sid] = (
            games[games["match_id"].astype(str) == sid]
            if games is not None and needed.issubset(set(games.columns)) else None
        )
    sub = sub_store[sid]
    if sub is not None and not sub.empty:
            gi = sub["game_no"].astype(int)
            cur = sub[gi == int(task.game_index)]
            ref = cur if not cur.empty else sub.iloc[:1]
            team_col = "red_team_id" if task.side == "blue" else "blue_team_id"
            opp_team = str(ref.iloc[0][team_col])
            earlier = sub[gi < int(task.game_index)]
            for row in earlier.itertuples(index=False):
                blue_team = str(getattr(row, "blue_team_id"))
                red_team = str(getattr(row, "red_team_id"))
                if blue_team == opp_team:
                    pick_col, ban_col = "picks_blue", "bans_blue"
                elif red_team == opp_team:
                    pick_col, ban_col = "picks_red", "bans_red"
                else:
                    continue
                for hid in _hero_list(getattr(row, pick_col, None)):
                    j = pos.get(int(hid))
                    if j is not None:
                        picks[j] += 1.0
                        used[j] += 1.0
                for hid in _hero_list(getattr(row, ban_col, None)):
                    j = pos.get(int(hid))
                    if j is not None:
                        bans[j] += BAN_USE_WEIGHT
                        used[j] += BAN_USE_WEIGHT
            detail.update(
                opp_team=opp_team, n_earlier_games=int(len(earlier)),
                source="games_table_strictly_earlier",
            )

    if detail["source"] == "none" or float(used.sum()) <= 0.0:
        state = task.state
        opp_used = set(int(h) for h in state.used(opp_side)) if hasattr(state, "used") else set()
        for hid in opp_used:
            j = pos.get(int(hid))
            if j is not None:
                picks[j] = 1.0
                used[j] = 1.0
        opp_bans = state.bans(opp_side) if hasattr(state, "bans") else []
        for hid in opp_bans:
            j = pos.get(int(hid))
            if j is not None:
                bans[j] = BAN_USE_WEIGHT
                used[j] += BAN_USE_WEIGHT
        detail.update(source="state_fearless_pool", fallback_used=True)

    detail["n_used_heroes"] = int((used > 0).sum())
    detail["n_picked_heroes"] = int((picks > 0).sum())
    result = (used, picks, detail)
    cache[key] = result
    return result


# ---------------------------------------------------------------------------
# deterministic descriptive pair/counter lookup
# ---------------------------------------------------------------------------


def load_pair_counter_table(ctx: AlgorithmContext) -> dict[str, np.ndarray] | None:
    """Load and aggregate the tyzy head-to-head table into ``ctx.hero_ids`` order.

    Returns ``{"wr": (n, n), "conf": (n, n)}`` where ``wr[i, j]`` is the
    descriptive head-to-head ``win_rate`` of hero ``i`` against hero ``j`` and
    ``conf[i, j] = n_matches / (n_matches + PICK_CONF_PSEUDO)``.  Duplicate rows
    (the source stores up to 5 rows per pair, one per position) are collapsed by
    a fixed n_matches-weighted mean and summed counts.  Missing pairs get
    ``wr = 0.5`` and ``conf = 0`` so they contribute exactly zero nudge.

    Returns ``None`` when the file/columns/hero overlap are unusable; the caller
    then uses the conditional-frequency fallback.  Cached on ``ctx``.
    """
    store = _cache(ctx, "_s12_pair_cache")
    if "table" in store:
        return store["table"]
    table: dict[str, np.ndarray] | None = None
    try:
        path = PROCESSED_DIR / "tyzy_pair_stats.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            if _PAIR_REQUIRED_COLUMNS.issubset(set(df.columns)):
                df = df[df["relation"] == "matchup"].copy()
                if not df.empty:
                    df["_wsum"] = df["win_rate"].astype(float) * df["n_matches"].astype(float)
                    grp = df.groupby(["hero_id", "other_hero_id"], sort=True, as_index=False).agg(
                        _wsum=("_wsum", "sum"), n_matches=("n_matches", "sum"),
                    )
                    grp["wr"] = grp["_wsum"] / np.maximum(grp["n_matches"], 1.0)
                    n = ctx.n_heroes
                    wr = np.full((n, n), 0.5, dtype=np.float64)
                    nm = np.zeros((n, n), dtype=np.float64)
                    pos = {int(h): i for i, h in enumerate(ctx.hero_ids)}
                    for row in grp.itertuples(index=False):
                        i = pos.get(int(row.hero_id))
                        j = pos.get(int(row.other_hero_id))
                        if i is not None and j is not None:
                            wr[i, j] = float(row.wr)
                            nm[i, j] = float(row.n_matches)
                    if np.any(nm > 0):
                        conf = nm / (nm + PICK_CONF_PSEUDO)
                        table = {"wr": wr, "conf": conf}
    except Exception:  # unusable table -> documented conditional-frequency fallback
        table = None
    store["table"] = table
    return table


# ---------------------------------------------------------------------------
# registered scorers
# ---------------------------------------------------------------------------


@register(
    "game_index_prior",
    description=(
        "Game-index bucket (1/2/3/4/5+) conditional pick/ban frequency, "
        "train-only (< cutoff), smoothed to the recent-window prior"
    ),
    surrogate=True,
    caveats=MANDATORY_CAVEAT + _SCOPE_NOTE,
)
def game_index_prior(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    cutoff = training_cutoff(ctx, task)
    scores, raw = _game_index_smoothed(task, ctx, cutoff, task.phase)
    task.meta.update({
        "s12_algo": "game_index_prior",
        "s12_cutoff": cutoff,
        "s12_game_bucket": game_index_bucket(task.game_index),
        "s12_cond_count_mass": float(raw.sum()),
        "s12_smooth_alpha": SMOOTH_ALPHA,
        "s12_prior": "recent_window_counts+meta_rate",
    })
    return legal_probs(scores, task.legal_mask)


@register(
    "opp_adapt_prior",
    description=(
        "Recent-window log prior adjusted by same-series earlier-opponent usage "
        "(ban side) and a descriptive head-to-head counter lookup (pick side)"
    ),
    surrogate=True,
    caveats=MANDATORY_CAVEAT + _SCOPE_NOTE,
)
def opp_adapt_prior(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    phase = task.phase
    as_of = str(task.as_of_date)[:10]
    base = ctx.window_counts(as_of, phase)
    meta = np.asarray(
        ctx.table.meta_ban_rate if phase == "ban" else ctx.table.meta_pick_rate,
        dtype=np.float64,
    )
    scores = np.log1p(np.maximum(base, 0.0)) + 0.5 * np.log(np.clip(meta, 1e-4, 1.0))
    scores = np.nan_to_num(scores, nan=0.0, posinf=30.0, neginf=-30.0)

    used, pick_freq, usage_detail = series_opponent_usage(task, ctx)
    task.meta.update({
        "s12_algo": "opp_adapt_prior",
        "s12_opp_side": usage_detail["opp_side"],
        "s12_opp_team": usage_detail["opp_team"],
        "s12_earlier_games": usage_detail["n_earlier_games"],
        "s12_usage_source": usage_detail["source"],
        "s12_usage_fallback": bool(usage_detail["fallback_used"]),
        "s12_n_opp_used_heroes": usage_detail["n_used_heroes"],
    })

    if phase == "ban":
        # Nudge toward opponent-used heroes.  Note: the benchmark's cross-game
        # ban pool already marks opponent *picks* illegal on ban steps, so the
        # legal_mask zeroes those entries; the effective channel is previously
        # opponent-*banned* heroes (which remain legal).  This interaction is
        # intentional and recorded, not hidden.
        peak = max(float(used.max()), 1.0)
        scores += BAN_BUMP_WEIGHT * (used / peak)
        task.meta.update({
            "s12_ban_mode": "opp_earlier_usage",
            "s12_ban_bump_peak": BAN_BUMP_WEIGHT,
        })
    else:
        table = load_pair_counter_table(ctx)
        if table is not None and float(pick_freq.sum()) > 0.0:
            weights = pick_freq / float(pick_freq.sum())
            centered = (table["wr"] - 0.5) * table["conf"]
            counter = centered @ weights  # sum_o w_o * conf[h,o] * (wr[h,o]-0.5)
            counter = np.nan_to_num(counter, nan=0.0, posinf=0.0, neginf=0.0)
            scores += PICK_PAIR_WEIGHT * np.tanh(PICK_PAIR_SCALE * counter)
            task.meta.update({
                "s12_pick_mode": "pair_head_to_head",
                "s12_pair_table": "data/processed/tyzy_pair_stats.parquet",
                "s12_pair_conf_pseudo": PICK_CONF_PSEUDO,
                "s12_counter_peak": float(np.max(np.abs(counter))),
            })
        else:
            cutoff = training_cutoff(ctx, task)
            smoothed, raw = _game_index_smoothed(task, ctx, cutoff, "pick")
            prior = np.log(np.clip(_recent_prior_probs(task, ctx, "pick"), 1e-12, 1.0))
            delta = np.clip(smoothed - prior, -8.0, 8.0)
            scores += PICK_FALLBACK_WEIGHT * np.tanh(delta)
            task.meta.update({
                "s12_pick_mode": "conditional_frequency_fallback",
                "s12_cutoff": cutoff,
                "s12_cond_count_mass": float(raw.sum()),
                "s12_pair_table": "unusable",
            })

    return legal_probs(scores, task.legal_mask)
