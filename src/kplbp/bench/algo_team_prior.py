"""S7 attribution: team-conditional frequency priors (no latent clustering).

The DRON-lite scorer in algo_opponent.py gained over the static meta prior.
This module tests whether that gain is merely *team-identity conditioning* by
removing PCA/k-means entirely and conditioning the frequency table on the
observed team id (blue/red) directly.

Both scorers are SURROGATES / mechanism tests: agreement with reconstructed
coach actions only, no win-rate claim, no deployed selector, no credible value.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from kplbp.bench.algorithms import AlgorithmContext, legal_probs, register
from kplbp.bench.tasks import DecisionTask

_CACHE_KEY = "_team_prior_cache"
_SMOOTH = 150.0
_RECENT_DAYS = 60


def _team_id(task: DecisionTask, ctx: AlgorithmContext) -> str | None:
    """Map match_id -> acting team id strictly from logged game metadata."""
    games = getattr(ctx.builder, "games", None)
    if games is None or "match_id" not in games.columns:
        return None
    rows = games[games["match_id"].astype(str) == str(task.series_id)]
    if rows.empty:
        return None
    col = "blue_team_id" if task.side == "blue" else "red_team_id"
    if col not in rows.columns:
        return None
    return str(rows.iloc[0][col])


def _build_tables(ctx: AlgorithmContext, cutoff_override: str | None = None) -> dict:
    """Counts[team, side, phase] -> hero vector, for full and recent history."""
    cache = getattr(ctx, _CACHE_KEY, None)
    if cache is not None and (cutoff_override is None or cache["cutoff"] <= cutoff_override):
        return cache
    n = ctx.n_heroes
    pos = getattr(ctx.builder, "_pos", {})
    games = getattr(ctx.builder, "games", None)
    cutoff = cutoff_override or getattr(ctx, "train_cutoff", "2026-09-01")
    out: dict = {"full": defaultdict(lambda: np.zeros(n)),
                 "recent": defaultdict(lambda: np.zeros(n)),
                 "ids": {}, "cutoff": cutoff}
    if games is None:
        setattr(ctx, _CACHE_KEY, out)
        return out

    cutoff = out["cutoff"]
    recent_lo = (pd.Timestamp(cutoff) - timedelta(days=_RECENT_DAYS)).strftime("%Y-%m-%d")
    for row in games.itertuples(index=False):
        date = str(getattr(row, "date_str", ""))[:10]
        if not date or date >= cutoff:
            continue
        for side in ("blue", "red"):
            team = str(getattr(row, f"{side}_team_id"))
            out["ids"].setdefault(str(getattr(row, "match_id")), {})[side] = team
            for phase, col in (("pick", f"picks_{side}"), ("ban", f"bans_{side}")):
                vals = getattr(row, col, None)
                if vals is None:
                    continue
                for hero in vals:
                    h = pos.get(int(hero))
                    if h is None:
                        continue
                    out["full"][(team, side, phase)][h] += 1.0
                    if date >= recent_lo:
                        out["recent"][(team, side, phase)][h] += 1.0
    setattr(ctx, _CACHE_KEY, out)
    return out


def _score(task: DecisionTask, ctx: AlgorithmContext, *, recent: bool) -> np.ndarray:
    as_of = str(task.as_of_date)[:10]
    cap = (datetime.strptime(as_of, "%Y-%m-%d") - timedelta(days=2)).strftime("%Y-%m-%d")
    tables = _build_tables(ctx, cap)
    limit = min(tables["cutoff"], cap)
    task.meta["team_prior_cutoff"] = limit

    team = tables["ids"].get(str(task.series_id), {}).get(task.side)
    if team is None:
        team = _team_id(task, ctx)
    if team is None:
        task.meta["team_prior_fallback"] = "team_unknown"
        base = np.asarray(ctx.table.meta_ban_rate if task.phase == "ban"
                          else ctx.table.meta_pick_rate, dtype=np.float64)
        return legal_probs(base + 1e-3, task.legal_mask)

    counts = tables["recent" if recent else "full"].get(
        (team, task.side, task.phase), np.zeros(ctx.n_heroes))
    base = np.asarray(ctx.table.meta_ban_rate if task.phase == "ban"
                      else ctx.table.meta_pick_rate, dtype=np.float64)
    if recent:
        base = np.log1p(ctx.window_counts(as_of, task.phase)) + 0.5 * np.log(np.clip(base, 1e-4, 1.0))
        base = np.exp(np.clip(base - base.max(), -30, 0))
    else:
        base = base / max(base.sum(), 1e-12)
    # Dirichlet-style count smoothing in probability space; log-space
    # smoothing with a large weight would collapse the distribution.
    mass = float(counts.sum())
    smoothed = (counts + _SMOOTH * base) / max(mass + _SMOOTH, 1e-12)
    scores = np.log(np.clip(smoothed, 1e-9, 1.0))
    task.meta["team_prior_team"] = team
    return legal_probs(scores, task.legal_mask)


@register(
    "team_conditional_prior",
    description="Team-conditional pick/ban frequency (no latent clustering), smoothed to meta",
    surrogate=True,
    caveats="MECHANISM TEST ONLY: team-conditional frequency, reconstructed labels, no win-rate claim, NOT the deployed selector.",
)
def team_conditional_prior(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _score(task, ctx, recent=False)


@register(
    "team_conditional_recent",
    description="Team-conditional frequency in trailing 60d, smoothed to the recent-window prior",
    surrogate=True,
    caveats="MECHANISM TEST ONLY: team-conditional recent frequency, reconstructed labels, no win-rate claim, NOT the deployed selector.",
)
def team_conditional_recent(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _score(task, ctx, recent=True)
