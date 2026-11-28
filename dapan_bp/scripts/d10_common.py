# -*- coding: utf-8 -*-
"""D10 shared data layer. Read-only on all source data; writes nothing by itself.

口径 (all tasks inherit):
- peak dedup key = (gameSvr, gameSeq, global_order) -> 59,560 rows / 2,978 games.
- target_won is scraper-account perspective; team win comes from winCamp (1=blue).
- fresh: game_key/date/hero_id/team/kind; 4,688 games / 32 days (10-18..11-19).
- ban rate[hero, day] = bans of hero that day / total bans that day (share, not per-game).
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = os.path.join(ROOT, "dapan_bp", "data", "processed")
KB = os.path.join(ROOT, "dapan_bp", "data", "kb")
OUT = os.path.join(ROOT, "dapan_bp")

CLUSTER = [517, 157, 503, 156, 186, 193, 523, 527]  # D2 KPL-only ban cluster


# --------------------------------------------------------------------------- #
# loaders
# --------------------------------------------------------------------------- #
def load_peak_dedup() -> pd.DataFrame:
    q = pd.read_parquet(os.path.join(BASE, "player_bp_peak.parquet"))
    d = q.drop_duplicates(["gameSvr", "gameSeq", "global_order"]).copy()
    dt = pd.to_datetime(d.battle_ts, unit="s", utc=True) + pd.Timedelta(hours=8)
    d["date"] = dt.dt.date.astype(str)
    d["datetime"] = dt
    d["game_key"] = d.gameSvr.astype(str) + "_" + d.gameSeq.astype(str)
    return d.reset_index(drop=True)


def load_fresh() -> pd.DataFrame:
    f = pd.read_parquet(os.path.join(BASE, "peak_bp_fresh.parquet"))
    return f


def load_kpl() -> pd.DataFrame:
    k = pd.read_parquet(os.path.join(BASE, "games.parquet"))
    k["date"] = pd.to_datetime(k.date)
    k["day"] = k.date.dt.date.astype(str)
    return k


def load_prior(snapshot="new") -> pd.DataFrame:
    fn = "dapan_prior.parquet" if snapshot == "new" else "dapan_prior_20261105.parquet"
    return pd.read_parquet(os.path.join(BASE, fn))


# --------------------------------------------------------------------------- #
# vector builders
# --------------------------------------------------------------------------- #
def ban_rate_vector(df: pd.DataFrame, kind="ban", universe=None) -> pd.Series:
    """One ban/pick-share vector over `universe` from a set of rows."""
    sub = df[df.kind == kind]
    c = sub.hero_id.value_counts()
    total = len(sub)
    if universe is None:
        universe = sorted(c.index.tolist())
    return pd.Series({h: c.get(h, 0) / total if total else 0.0 for h in universe})


def daily_vectors(df: pd.DataFrame, kind="ban", universe=None, min_games=1) -> dict:
    """Return {date: pd.Series(rate vector)}, plus game counts."""
    rows = {}
    games = df.groupby("date").game_key.nunique() if "game_key" in df else \
            df.groupby("date").apply(lambda g: g.groupby(["gameSvr","gameSeq"]).ngroups,
                                     include_groups=False)
    for day, sub in df.groupby("date"):
        n = int(games.get(day, 0))
        if n < min_games:
            continue
        rows[day] = (ban_rate_vector(sub, kind=kind, universe=universe), n)
    return rows


def hero_universe(df: pd.DataFrame, kind="ban", min_total=5) -> list:
    c = df[df.kind == kind].hero_id.value_counts()
    return sorted(c[c >= min_total].index.tolist())


# --------------------------------------------------------------------------- #
# stats helpers
# --------------------------------------------------------------------------- #
def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return np.nan
    r = stats.spearmanr(a[m], b[m]).statistic
    return float(r)


def pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return np.nan
    return float(stats.pearsonr(a[m], b[m]).statistic)


def boot_corr(a, b, kind="spearman", B=2000, seed=0):
    """Bootstrap CI by resampling hero indices with replacement."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    n = len(a)
    if n < 3:
        return np.nan, (np.nan, np.nan)
    fn = spearman if kind == "spearman" else pearson
    point = fn(a, b)
    rng = np.random.default_rng(seed)
    vals = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        vals[i] = fn(a[idx], b[idx])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(point), (float(lo), float(hi))


def beta_shrink(k, n, prior=0.5, m=20.0):
    return (k + prior * m) / (n + m) if n > 0 else np.nan


def partial_corr(x, y, z):
    """Pearson partial corr of x,y controlling for z (list of covariates)."""
    X = np.column_stack([np.ones(len(x))] + [np.asarray(c, float) for c in z])
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(X).all(axis=1)
    rx = x[m] - X[m] @ np.linalg.lstsq(X[m], x[m], rcond=None)[0]
    ry = y[m] - X[m] @ np.linalg.lstsq(X[m], y[m], rcond=None)[0]
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return (c-h, c+h)


def write_json(obj, path):
    import json
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    assert os.path.getsize(path) > 0, path
    print(f"[write] {path} ({os.path.getsize(path)} bytes)")
