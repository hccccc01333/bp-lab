"""Development point 3 (full sample): return to meta-deviation.

Model-based surprisal on the 2026-10 holdout (dev3_surprisal_return.py) is
underpowered (165 games).  Here we use an external, strictly as-of meta prior
that covers every game: 91m 赛事 pick_rate + ban_rate on the last date before
the series.  For each game and side we compute

    surprisal_side = -mean_h log( p_meta(h) ),   p_meta(h) = presence(h)/sum

over that side's 5 bans + 5 picks.  A side with high surprisal used off-meta
heroes.  We test:

  * game level: blue_win ~ Δsurprisal + Δmean_hero_winrate + controls,
    standard errors clustered by series.
  * series level: team mean surprisal vs series win.
  * quintiles of Δsurprisal vs win rate (non-parametric shape).

If deviation pays, the coefficient is positive and significant.  If it is zero
or negative, the "RL can beat the meta by exploring" story has no data support.

Usage
-----
    python scripts/dev3_meta_surprisal.py --prior presence
    python scripts/dev3_meta_surprisal.py --prior win_rate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/dev3_meta_surprisal_{prior}.json"


def asof_matrix(daily: pd.DataFrame, dates: np.ndarray, hero_ids: list[int],
                metric: str, lag_days: int = 2) -> np.ndarray:
    """Rows = target dates, cols = hero_ids, value = latest snapshot strictly
    before (date - lag_days).  Lag>=1 is required: the 91m 赛事 snapshot
    labelled d contains the outcome of KPL games played on d+1."""
    dd = daily[daily["bracket"] == "赛事"].copy()
    wide = dd.pivot_table(index="date", columns="hero_id", values=metric, aggfunc="last")
    wide = wide.reindex(columns=hero_ids)
    idx = pd.to_datetime(wide.index).to_numpy(dtype="datetime64[D]")
    tgt = np.array([np.datetime64(pd.Timestamp(d).date(), "D") for d in dates], dtype="datetime64[D]")
    if lag_days:
        tgt = tgt - np.timedelta64(lag_days, "D")
    pos = np.searchsorted(idx, tgt, side="left") - 1
    pos = np.clip(pos, 0, len(idx) - 1)
    mat = wide.to_numpy(dtype=float)
    out = mat[pos]
    # fall back to cross-sectional mean where the hero is missing
    rm = np.nanmean(mat, axis=1, keepdims=True)[pos]
    return np.where(np.isnan(out), rm, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prior", choices=["presence", "win_rate"], default="presence")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()

    games = pd.read_parquet(ROOT / "data/processed/games.parquet")
    daily = pd.read_parquet(ROOT / "data/processed/91m/hero_daily.parquet",
                            columns=["date", "hero_id", "bracket", "win_rate", "pick_rate", "ban_rate"])
    first = pd.to_datetime(daily.loc[daily["bracket"] == "赛事", "date"].min())
    games = games[pd.to_datetime(games["date"]) > first].copy()
    hero_ids = sorted({int(h) for h in pd.concat([games["picks_blue"], games["picks_red"],
                                                 games["bans_blue"], games["bans_red"]]).explode().dropna()})
    hero_ids = [h for h in hero_ids if h > 0]
    hid = {h: i for i, h in enumerate(hero_ids)}
    dates = games["date"].to_numpy()

    if args.prior == "presence":
        raw = asof_matrix(daily, dates, hero_ids, "ban_rate") + asof_matrix(daily, dates, hero_ids, "pick_rate")
    else:
        raw = asof_matrix(daily, dates, hero_ids, "win_rate")
    # normalise each date into a probability distribution over heroes
    rowsum = raw.sum(axis=1, keepdims=True)
    rowsum = np.where(rowsum <= 0, 1e-9, rowsum)
    prob = np.clip(raw / rowsum, 1e-8, None)
    winmat = asof_matrix(daily, dates, hero_ids, "win_rate")

    def side_stats(picks_col: str, bans_col: str):
        s = np.zeros(len(games)); w = np.zeros(len(games))
        for col in (picks_col, bans_col):
            for i, arr in enumerate(games[col]):
                hs = [hid.get(int(h)) for h in arr if int(h) in hid and int(h) > 0]
                if hs:
                    s[i] += -np.log(prob[i, hs]).mean()
                    w[i] += winmat[i, hs].mean()
        return s / 2.0, w / 2.0

    sb, wb = side_stats("picks_blue", "bans_blue")
    sr, wr = side_stats("picks_red", "bans_red")
    keep = ["match_id", "date", "year", "blue_win", "elo_diff_blue", "blue_is_team1",
            "game_index", "series_score_blue_before", "series_score_red_before"]
    g = games[[c for c in keep if c in games.columns]].copy()
    g["surp_b"], g["surp_r"] = sb, sr
    g["d_surp"] = sb - sr                      # blue minus red
    g["d_herowin"] = wb - wr                   # control: quality of heroes used
    g["blue_win"] = g["blue_win"].astype(float)
    g = g.replace([np.inf, -np.inf], np.nan).dropna(subset=["d_surp", "d_herowin"])
    n = len(g)
    print(f"[dev3-prior] prior={args.prior} games={n} heroes={len(hero_ids)} "
          f"mean d_surp={g['d_surp'].mean():.3f} SD={g['d_surp'].std():.3f}")

    # ---- game level LPM with series-clustered SE + series bootstrap ----
    for c in ("elo_diff_blue", "elo_diff"):
        if c in g.columns:
            g["elo_100"] = g[c] / 100.0
            break
    # score_blue + score_red == game_index - 1 (perfect collinearity), so use
    # only the score DIFFERENCE alongside game_index.
    g["score_diff"] = g["series_score_blue_before"] - g["series_score_red_before"]
    cols = ["d_surp", "d_herowin", "elo_100", "blue_is_team1", "game_index", "score_diff"]
    sub = g.dropna(subset=cols + ["blue_win"])
    X = np.column_stack([np.ones(len(sub))] + [sub[c].to_numpy(float) for c in cols])
    y = sub["blue_win"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    cluster = sub["match_id"].astype(str).to_numpy()
    meat = np.zeros((X.shape[1], X.shape[1]))
    for s in np.unique(cluster):
        m = cluster == s
        u = X[m].T @ resid[m]
        meat += np.outer(u, u)
    xtx_inv = np.linalg.inv(X.T @ X)
    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.diag(cov))
    names = ["intercept"] + cols
    print("[dev3-prior] LPM:")
    for nm, b, s in zip(names, beta, se):
        print(f"  {nm:28s} {b:+.5f} ± {s:.5f}  t={b/s:+.2f}")

    rng = np.random.default_rng(0)
    us = np.unique(cluster)
    boots = []
    for _ in range(args.boot):
        take = rng.choice(us, len(us), replace=True)
        idx = np.concatenate([np.where(cluster == s)[0] for s in take])
        b, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        boots.append(b[1])
    ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    print(f"[dev3-prior] d_surp beta bootstrap CI=[{ci[0]:+.5f},{ci[1]:+.5f}]")

    # ---- quintiles ----
    sub = sub.copy()
    sub["q"] = pd.qcut(sub["d_surp"], 5, labels=False)
    qt = sub.groupby("q")["blue_win"].agg(["mean", "size"])
    print("[dev3-prior] win rate by d_surp quintile (low surprise -> high):")
    for q, row in qt.iterrows():
        print(f"  q{q}: {row['mean']:.4f}  n={int(row['size'])}")

    # ---- point-biserial ----
    r, p = stats.pearsonr(sub["d_surp"], sub["blue_win"])
    print(f"[dev3-prior] corr(d_surp, blue_win)={r:+.4f} p={p:.4g}")

    payload = {
        "args": vars(args), "n_games": n, "n_heroes": len(hero_ids),
        "lpm": {nm: {"beta": float(b), "se": float(s)} for nm, b, s in zip(names, beta, se)},
        "d_surp_boot_ci": ci, "quintiles": qt.to_dict("index"),
        "corr": {"r": float(r), "p": float(p)},
    }
    out = ROOT / f"reports/dev3_meta_surprisal_{args.prior}_lag2.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[dev3-prior] wrote {out}")


if __name__ == "__main__":
    main()
