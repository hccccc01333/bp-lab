"""Development point 1: is there a measurable value in BO-series hero-pool resources?

Question
--------
JueWuDraft (IEEE ToG 2021) defines the reward of a best-of-N draft as the SUM of
per-game predicted win probabilities, and BPCoach (CSCW 2024) merely asserts that
coaches trade off "average strength over N rounds" against "immediate strength in
a single round".  Nobody has estimated whether *saving high-value heroes for later
games* actually changes the probability of winning the current game.

Design
------
Unit: game t >= 2 inside a series (game 1 has no prior usage, so no variation).

    y_it   = 1 if team1 wins game t
    d_it   = budget(team1, unused before t) - budget(team2, unused before t)
    x_it   = [d_it, elo_diff/100, blue_is_team1, game_index, score1-score2]

    y_it = a_i + beta * d_it + gamma * x_it + eps_it      (a_i = series fixed effect)

The series fixed effect absorbs team identity, league, year and every other
series-level attribute.  Standard errors: series-cluster bootstrap.

Hero strength is an EXTERNAL as-of-date quantity from the 91m `赛事` bracket:
    strength(h, date) = pick_rate(h, date) + ban_rate(h, date)
using the last snapshot strictly BEFORE the series date, so no same-series or
same-game outcome can leak into the regressor.

Two placebos:
  A. permute hero strengths across hero ids (global shuffle, 200 draws);
  B. replace each team's actual unused set with a random set of equal size
     (200 draws) -- this keeps "how many games have been played" but destroys
     *which* heroes were saved.

Verdict rule
------------
If the observed beta is inside the placebo 95% band, the "resource value" story
is folklore and BO7 should be treated as rule-correctness work only.  If it is
outside, beta is the first estimate of win-probability per unit of saved hero
value and can be used for reward shaping.

Usage
-----
    python scripts/dev1_series_resource_value.py
    python scripts/dev1_series_resource_value.py --metric win_rate --placebos 500
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GAMES = ROOT / "data/processed/games.parquet"
DAILY = ROOT / "data/processed/91m/hero_daily.parquet"
OUT_JSON = ROOT / "reports/dev1_series_resource_value.json"
OUT_MD = ROOT / "reports/dev1_series_resource_value.md"

COLS = ["budget", "elo", "blue", "game_index", "score_diff"]


def asof_strength(daily: pd.DataFrame, series_dates: pd.Series, hero_ids: list[int],
                  metric: str, bracket: str, lag_days: int = 0) -> np.ndarray:
    """(n_series, n_heroes) matrix of as-of hero strength.

    Uses the last daily snapshot with date strictly less than (series date -
    lag_days).  NOTE: the 91m 赛事 snapshot labelled date d was found to
    already contain the outcomes of KPL games played on date d+1, so a lag of
    at least 1 extra day is required for leak-free win_rate.  Default 0 keeps
    the historical behaviour for reproducibility.
    """
    d = daily[daily["bracket"] == bracket].copy()
    if metric in ("presence", "presence_residual"):
        d["value"] = d["pick_rate"].astype(float) + d["ban_rate"].astype(float)
    else:
        d["value"] = d["win_rate"].astype(float)
    wide = d.pivot_table(index="date", columns="hero_id", values="value", aggfunc="last")
    wide = wide.reindex(columns=hero_ids)
    dates = pd.to_datetime(wide.index).to_numpy(dtype="datetime64[D]")
    mat = wide.to_numpy(dtype=float)
    # fill NaNs with that row's cross-sectional mean (keeps the matrix dense)
    row_mean = np.nanmean(mat, axis=1, keepdims=True)
    mat = np.where(np.isnan(mat), row_mean, mat)
    if metric.endswith("_residual"):
        # remove a hero's own baseline: value = deviation from that hero's
        # history mean.  A saved hero is then "hotter than usual", not "famous".
        mat = mat - np.nanmean(mat, axis=0, keepdims=True)
    dates_u = pd.to_datetime(series_dates).to_numpy(dtype="datetime64[D]")
    if lag_days:
        dates_u = dates_u - np.timedelta64(lag_days, "D")
    idx = np.searchsorted(dates, dates_u, side="left") - 1
    bad = idx < 0
    if bad.any():
        raise SystemExit(f"{bad.sum()} series precede the first {bracket} snapshot")
    return mat[idx]


def build_design(args) -> dict:
    games = pd.read_parquet(GAMES).sort_values(["match_id", "game_index"])
    daily = pd.read_parquet(DAILY)
    # The pro (`赛事`) bracket only starts 2022-05-11.  Restrict to series with an
    # available as-of snapshot rather than mixing brackets whose scales differ.
    if args.bracket == "赛事":
        first = pd.to_datetime(daily.loc[daily["bracket"] == "赛事", "date"].min())
        games = games[pd.to_datetime(games["date"]) > first].copy()
    if args.min_year:
        games = games[games["year"] >= args.min_year].copy()
    if args.bo:
        games = games[games["bo"] == args.bo].copy()
    # game_index filtering is applied AFTER replaying the whole series (below),
    # so earlier games still populate the fearless pool correctly.

    hero_ids = sorted({int(h) for col in ("picks_blue", "picks_red")
                       for picks in games[col] for h in picks})
    hid_pos = {h: i for i, h in enumerate(hero_ids)}
    all_mask = np.ones(len(hero_ids), dtype=bool)

    series_ids = games["match_id"].drop_duplicates().tolist()
    s_pos = {s: i for i, s in enumerate(series_ids)}
    # one date per series
    sdate = games.groupby("match_id")["date"].first().reindex(series_ids)
    strength = asof_strength(daily, sdate, hero_ids, args.metric, args.bracket,
                             getattr(args, "lag_days", 0))

    used: dict[tuple[str, str], set[int]] = defaultdict(set)
    rows = []
    for rec in games.itertuples(index=False):
        t1, t2 = rec.team1_id, rec.team2_id
        k1, k2 = (rec.match_id, t1), (rec.match_id, t2)
        u1, u2 = used[k1], used[k2]
        m1 = all_mask.copy()
        m2 = all_mask.copy()
        for h in u1:
            m1[hid_pos[h]] = False
        for h in u2:
            m2[hid_pos[h]] = False
        s = s_pos[rec.match_id]
        b1 = float(strength[s][m1].sum())
        b2 = float(strength[s][m2].sum())
        unused_idx1 = np.flatnonzero(m1)
        unused_idx2 = np.flatnonzero(m2)
        y = int(rec.team1_win)
        rows.append({
            "series": rec.match_id, "s": s, "y": y,
            "budget": b1 - b2,
            "elo": float(rec.elo_diff) / 100.0,
            "blue": 1.0 if rec.blue_is_team1 else 0.0,
            "game_index": float(rec.game_index),
            "score_diff": float(rec.series_score1_before - rec.series_score2_before),
            "u1": unused_idx1, "u2": unused_idx2,
        })
        # update AFTER the decision (fearless pool is consumed by this game)
        u1.update(int(h) for h in rec.picks_blue if rec.blue_team_id == t1)
        u1.update(int(h) for h in rec.picks_red if rec.red_team_id == t1)
        u2.update(int(h) for h in rec.picks_blue if rec.blue_team_id == t2)
        u2.update(int(h) for h in rec.picks_red if rec.red_team_id == t2)

    df = pd.DataFrame(rows)
    df = df[(df["game_index"] >= max(2, args.game_min)) &
            (df["game_index"] <= args.game_max)].reset_index(drop=True)
    return {
        "df": df, "strength": strength, "hero_ids": hero_ids,
        "n_series_all": len(series_ids),
    }


def within_fit(y: np.ndarray, X: np.ndarray, s: np.ndarray, n_s: int,
               boot: int, seed: int, sandwich: bool = True) -> dict:
    """Series fixed effects via within-demeaning + series-cluster bootstrap."""
    yd = y.copy().astype(float)
    Xd = X.copy().astype(float)
    for j in range(Xd.shape[1]):
        Xd[:, j] -= np.bincount(s, weights=Xd[:, j], minlength=n_s)[s]
    yd -= np.bincount(s, weights=yd, minlength=n_s)[s]
    xtx = Xd.T @ Xd
    inv = np.linalg.pinv(xtx)
    beta = inv @ (Xd.T @ yd)
    r = yd - Xd @ beta
    n, k = Xd.shape
    if sandwich:
        # cluster-robust sandwich (analytic)
        meat = np.zeros_like(xtx)
        for i in np.unique(s):
            m = s == i
            g = Xd[m].T @ r[m]
            meat += np.outer(g, g)
        corr = n_s / max(n_s - 1, 1) * (n - 1) / (n - k)
        cov = corr * inv @ meat @ inv
        se = np.sqrt(np.diag(cov))
    else:
        se = np.full(k, np.nan)

    # cluster bootstrap
    rng = np.random.default_rng(seed)
    series_present = np.unique(s)
    boots = np.empty((boot, len(beta)))
    for b in range(boot):
        pick = rng.choice(series_present, size=len(series_present), replace=True)
        idx = np.concatenate([np.flatnonzero(s == i) for i in pick])
        xb, yb = Xd[idx], yd[idx]
        A = xb.T @ xb
        boots[b] = np.linalg.lstsq(A, xb.T @ yb, rcond=None)[0]
    return {"beta": beta, "se": se, "boot": boots, "n": n, "k": len(beta),
            "resid_sd": float(np.std(r))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", choices=["presence", "presence_residual",
                                         "win_rate", "win_rate_residual"],
                    default="presence")
    ap.add_argument("--bracket", default="赛事")
    ap.add_argument("--lag-days", type=int, default=2,
                    help="extra days before the series when taking the 91m snapshot; "
                         "use >=1 for win_rate because the labelled snapshot leaks "
                         "the following day's KPL results")
    ap.add_argument("--min-year", type=int, default=0,
                    help="restrict to series from this year onwards")
    ap.add_argument("--bo", type=int, default=0, help="restrict to this BO (0=all)")
    ap.add_argument("--game-min", type=int, default=2)
    ap.add_argument("--game-max", type=int, default=99)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--placebos", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    d = build_design(args)
    df = d["df"]
    s = df["s"].to_numpy()
    n_s = int(d["n_series_all"])
    y = df["y"].to_numpy(float)
    X = df[COLS].to_numpy(float, copy=True)
    X[:, 0] = (X[:, 0] - X[:, 0].mean()) / max(X[:, 0].std(), 1e-9)  # z-scored budget diff

    real = within_fit(y, X, s, n_s, args.boot, args.seed)
    names = ["budget_z", "elo_100", "blue_is_team1", "game_index", "score_diff"]
    print(f"n games={real['n']}  n series used={len(np.unique(s))}  "
          f"budget SD raw={df['budget'].std():.3f}")
    for nm, b, se in zip(names, real["beta"], real["se"]):
        lo, hi = np.percentile(real["boot"][:, names.index(nm)], [2.5, 97.5])
        print(f"  {nm:14s} beta={b:+.5f}  clusterSE={se:.5f}  bootCI=[{lo:+.5f},{hi:+.5f}]")

    rng = np.random.default_rng(args.seed + 1)
    # Placebo A: permute hero strengths across ids (same permutation for all series)
    pa = []
    for _ in range(args.placebos):
        perm = rng.permutation(len(d["hero_ids"]))
        st = d["strength"][:, perm]
        bud = np.array([st[si][row.u1].sum() - st[si][row.u2].sum()
                        for si, row in zip(s, df.itertuples(index=False))])
        Xp = X.copy()
        Xp[:, 0] = (bud - bud.mean()) / max(bud.std(), 1e-9)
        pa.append(within_fit(y, Xp, s, n_s, 0, args.seed, sandwich=False)["beta"][0])
    pa = np.asarray(pa)

    # Placebo B: random unused sets of the same size
    pb = []
    for _ in range(args.placebos):
        bud = np.empty(len(df))
        for i, row in enumerate(df.itertuples(index=False)):
            n1, n2 = len(row.u1), len(row.u2)
            # The two teams' unused sets may overlap, so sample each team's
            # replacement set independently (without replacement within a team).
            h1 = rng.choice(len(d["hero_ids"]), size=n1, replace=False)
            h2 = rng.choice(len(d["hero_ids"]), size=n2, replace=False)
            bud[i] = d["strength"][s[i]][h1].sum() - d["strength"][s[i]][h2].sum()
        Xp = X.copy()
        Xp[:, 0] = (bud - bud.mean()) / max(bud.std(), 1e-9)
        pb.append(within_fit(y, Xp, s, n_s, 0, args.seed, sandwich=False)["beta"][0])
    pb = np.asarray(pb)

    b_real = float(real["beta"][0])
    lo_a, hi_a = np.percentile(pa, [2.5, 97.5])
    lo_b, hi_b = np.percentile(pb, [2.5, 97.5])
    verdict = "NO RESOURCE VALUE (inside placebo band)" if (
        lo_a <= b_real <= hi_a and lo_b <= b_real <= hi_b) else "OUTSIDE placebo band"

    print(f"\nreal budget beta = {b_real:+.5f} (per SD of budget diff)")
    print(f"placebo A (permuted hero value): mean={pa.mean():+.5f} "
          f"95%=[{lo_a:+.5f},{hi_a:+.5f}]  p2s={np.mean(np.abs(pa) >= abs(b_real)):.3f}")
    print(f"placebo B (random saved sets):   mean={pb.mean():+.5f} "
          f"95%=[{lo_b:+.5f},{hi_b:+.5f}]  p2s={np.mean(np.abs(pb) >= abs(b_real)):.3f}")
    print(f"verdict: {verdict}")

    payload = {
        "args": vars(args), "n_games": real["n"], "n_series": len(np.unique(s)),
        "budget_raw_sd": float(df["budget"].std()),
        "coef": {nm: {"beta": float(b), "cluster_se": float(se),
                      "boot95": [float(np.percentile(real["boot"][:, i], 2.5)),
                                 float(np.percentile(real["boot"][:, i], 97.5))]}
                 for i, (nm, b, se) in enumerate(zip(names, real["beta"], real["se"]))},
        "placebo_A_permuted_value": {"mean": float(pa.mean()),
                                     "q025": float(lo_a), "q975": float(hi_a),
                                     "two_sided_p": float(np.mean(np.abs(pa) >= abs(b_real)))},
        "placebo_B_random_saved": {"mean": float(pb.mean()),
                                   "q025": float(lo_b), "q975": float(hi_b),
                                   "two_sided_p": float(np.mean(np.abs(pb) >= abs(b_real)))},
        "verdict": verdict,
    }
    tag = args.metric
    if args.lag_days:
        tag += f"_lag{args.lag_days}"
    if args.min_year:
        tag += f"_from{args.min_year}"
    if args.bo:
        tag += f"_bo{args.bo}"
    if args.game_min > 2 or args.game_max < 99:
        tag += f"_g{args.game_min}-{args.game_max}"
    out_json = OUT_JSON.with_name(f"{OUT_JSON.stem}_{tag}.json")
    out_md = OUT_MD.with_name(f"{OUT_MD.stem}_{tag}.md")
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    lines = [
        "# 发展 1：全局 BP 资源价值",
        "",
        f"数据：{real['n']} 个 game（每系列 game_index≥2），{len(np.unique(s))} 个系列；"
        f"英雄强度 = 91m `{args.bracket}` bracket 的 `{args.metric}`，as-of 系列开赛日（严格早于）。",
        "",
        "| 变量 | β | cluster SE | 系列 bootstrap 95% CI |",
        "|---|---:|---:|---|",
    ]
    for nm, b, se in zip(names, real["beta"], real["se"]):
        i = names.index(nm)
        lo, hi = np.percentile(real["boot"][:, i], [2.5, 97.5])
        lines.append(f"| {nm} | {b:+.5f} | {se:.5f} | [{lo:+.5f}, {hi:+.5f}] |")
    lines += [
        "",
        f"预算差原始 SD = {df['budget'].std():.3f}；β 按 1 SD 标准化。",
        "",
        "## 安慰剂",
        "",
        f"- A（跨英雄置换强度）：mean {pa.mean():+.5f}, "
        f"95% [{lo_a:+.5f}, {hi_a:+.5f}], two-sided p = "
        f"{np.mean(np.abs(pa) >= abs(b_real)):.3f}",
        f"- B（同等大小的随机剩余集）：mean {pb.mean():+.5f}, "
        f"95% [{lo_b:+.5f}, {hi_b:+.5f}], two-sided p = "
        f"{np.mean(np.abs(pb) >= abs(b_real)):.3f}",
        "",
        f"**判定：{verdict}**",
        "",
        "复现：`python scripts/dev1_series_resource_value.py"
        f" --metric {args.metric} --boot {args.boot} --placebos {args.placebos}`",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {out_json} and {out_md}")


if __name__ == "__main__":
    main()
