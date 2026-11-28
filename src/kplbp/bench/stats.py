"""Clustered uncertainty statistics for the benchmark.

Decisions inside one series (or one league when a series id is missing) are
correlated; a per-decision bootstrap would understate uncertainty.  All random
routines use ``np.random.default_rng(seed)`` and are reproducible.
"""

from __future__ import annotations

from collections import defaultdict
from math import sqrt
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats as sps


def wilson_ci(successes: int | float, trials: int, *, z: float = 1.96) -> dict[str, float]:
    """Wilson score interval for a binomial proportion."""
    if trials <= 0:
        return {"p": float("nan"), "low": float("nan"), "high": float("nan"), "n": 0}
    p = float(successes) / float(trials)
    z2 = z * z
    den = 1.0 + z2 / trials
    center = (p + z2 / (2 * trials)) / den
    half = z * sqrt(p * (1 - p) / trials + z2 / (4 * trials * trials)) / den
    return {
        "p": p,
        "low": max(0.0, center - half),
        "high": min(1.0, center + half),
        "n": int(trials),
    }


def resolve_clusters(
    series_ids: Sequence[Any], league_ids: Sequence[Any] | None = None,
) -> tuple[np.ndarray, str]:
    """Cluster by series; fall back to league when the series id is missing."""
    s = np.asarray([str(x).strip() for x in series_ids])
    missing = np.asarray([x in ("", "nan", "None", "NoneType", "-1") for x in s])
    if not missing.any():
        return s, "series"
    if league_ids is None:
        return np.asarray(["unknown"] * len(s)), "unknown"
    l = np.asarray([str(x).strip() for x in league_ids])
    out = np.where(missing, l, s)
    return out, "league_fallback"


def cluster_means(values: Sequence[float], clusters: Sequence[Any]) -> dict[str, float]:
    """Mean of ``values`` per cluster (used to form paired differences)."""
    acc: dict[str, list[float]] = defaultdict(list)
    for v, c in zip(values, clusters):
        acc[str(c)].append(float(v))
    return {k: float(np.mean(v)) for k, v in acc.items() if v}


def paired_cluster_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    clusters: Sequence[Any],
    *,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired cluster bootstrap for ``mean(a) - mean(b)``.

    The two arms are differenced *within* a cluster first, then whole clusters
    are resampled with replacement.  Single-cluster inputs cannot support a
    bootstrap; the function reports a deterministic degenerate interval.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or len(a) != len(clusters):
        raise ValueError("a, b and clusters must have the same length")
    cm_a, cm_b = cluster_means(a, clusters), cluster_means(b, clusters)
    keys = sorted(set(cm_a) & set(cm_b))
    if not keys:
        return {"delta": float("nan"), "ci": [float("nan"), float("nan")],
                "ci_level": ci, "n_clusters": 0, "bootstrap": False}
    diff = np.asarray([cm_a[k] - cm_b[k] for k in keys], dtype=float)
    delta = float(diff.mean())
    if len(keys) < 2 or n_boot <= 0:
        return {"delta": delta, "ci": [delta, delta], "ci_level": ci,
                "n_clusters": len(keys), "bootstrap": False}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boot = diff[draws].mean(axis=1)
    lo = float(np.quantile(boot, (1 - ci) / 2))
    hi = float(np.quantile(boot, 1 - (1 - ci) / 2))
    return {
        "delta": delta,
        "ci": [lo, hi],
        "ci_level": ci,
        "n_clusters": len(keys),
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "bootstrap": True,
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def sign_test(diffs: Sequence[float], *, alternative: str = "two-sided") -> dict[str, Any]:
    """Exact binomial sign test on paired differences (zeros dropped)."""
    d = np.asarray(diffs, dtype=float)
    pos = int(np.sum(d > 0))
    neg = int(np.sum(d < 0))
    ties = int(np.sum(d == 0))
    if pos + neg == 0:
        return {"positive": pos, "negative": neg, "ties": ties,
                "p": float("nan"), "alternative": alternative}
    res = sps.binomtest(pos, pos + neg, p=0.5, alternative=alternative)
    return {
        "positive": pos, "negative": neg, "ties": ties,
        "p": float(res.pvalue), "alternative": alternative,
    }


def multi_seed_summary(per_seed: Mapping[int | str, Mapping[str, float]]) -> dict[str, Any]:
    """Mean / sample SD / min / max of each metric across seeds."""
    metrics = sorted({m for values in per_seed.values() for m in values})
    out: dict[str, Any] = {}
    for m in metrics:
        vals = np.asarray([float(values[m]) for values in per_seed.values()
                           if m in values and np.isfinite(float(values[m]))], dtype=float)
        if len(vals) == 0:
            continue
        out[m] = {
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(vals.min()),
            "max": float(vals.max()),
            "n_seeds": int(len(vals)),
        }
    return out


def bootstrap_mean_ci(
    values: Sequence[float], *, n_boot: int = 2000, ci: float = 0.95, seed: int = 0,
) -> dict[str, Any]:
    """Non-parametric CI for a single arm (for reporting only; comparisons use pairs)."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return {"mean": float("nan"), "ci": [float("nan"), float("nan")]}
    rng = np.random.default_rng(seed)
    draw = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = np.quantile(draw, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"mean": float(v.mean()), "ci": [float(lo), float(hi)], "n": int(len(v))}
