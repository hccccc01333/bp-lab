"""Marginal win-rate gain from picks — the user's idea, done right with daily 91m data.

User idea: "pick a hero brings win-rate gain; start from 1v1, add both sides'
picks to 2v2, does the win rate drop?" Also: "look beyond 巅峰千强, that gives
more samples."

The getExplorer endpoint only has 1v1 data (2v2+ returns 0 in all segments).
But the daily hero data has per-hero win_rate in 5 brackets with full history
(2019-2026), so we can compute the marginal gain of a pick directly:

    marginal_gain(hero, date, bracket) = win_rate - 0.5

and build a team's lineup value incrementally as picks are added:
    value_k = sum of marginal_gain over the first k picks (BP order)

Validation on KPL game outcomes (ground truth):
  1. Predict blue_win from (blue_value - red_value) — AUC per bracket.
  2. Incremental: AUC using 1,2,3,4,5 picks — does signal strengthen or drop?
     (this is the "1v1 -> 2v2 -> ... win rate drop?" test)
  3. Date-aligned: use win_rate at the game's exact date (no version drift).
  4. Series-level bootstrap CI.
"""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def auc_ci(y, s, clusters, n_boot=1500, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); s = np.asarray(s)
    # precompute rows per cluster once
    by_cluster = defaultdict(list)
    for i, c in enumerate(clusters): by_cluster[c].append(i)
    us = sorted(by_cluster)
    group_rows = [np.array(by_cluster[u]) for u in us]
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(us), len(us))
        rows = np.concatenate([group_rows[k] for k in idx])
        if len(set(y[rows])) < 2: continue
        boots.append(roc_auc_score(y[rows], s[rows]))
    return [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict-prior", action="store_true", help="use only data strictly before game date (no same-day leak)")
    ap.add_argument("--out", type=Path, default=Path("reports/marginal_winrate_gain.json"))
    args = ap.parse_args()

    d = pd.read_parquet(ROOT / "data/processed/91m/hero_daily.parquet")
    g = pd.read_parquet(ROOT / "data/processed/games.parquet")
    g = g[(g["ban_count"] == 5) & (g["date"] >= "2024-10-01")].copy()
    g["date"] = pd.to_datetime(g["date"]).dt.strftime("%Y-%m-%d")

    # build date->hero->win_rate lookup per bracket (use nearest prior date)
    brackets = sorted(d.bracket.unique())
    report = {"brackets": brackets, "n_games": len(g), "incremental": {}}

    for bracket in brackets:
        sub = d[d.bracket == bracket].copy()
        sub["date"] = pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d")
        # pivot: index=date, columns=hero_id, values=win_rate
        piv = sub.pivot_table(index="date", columns="hero_id", values="win_rate", aggfunc="last")
        dates = np.array(piv.index)
        heroes = np.array(piv.columns)
        hero_col = {int(h): i for i, h in enumerate(heroes)}
        mat = np.nan_to_num(piv.values, nan=np.nan)  # (dates, heroes)
        # for each game, find latest date <= game date for each hero via searchsorted
        dd = pd.to_datetime(dates).values.astype("datetime64[D]")

        # precompute game date index once
        game_dates = pd.to_datetime(g["date"]).values.astype("datetime64[D]")
        gj = np.searchsorted(dd, game_dates, side="left" if args.strict_prior else "right") - 1

        def gain_vec(hids, j):
            v = 0.0; cnt = 0
            if j < 0: return 0.0
            for h in hids:
                c = hero_col.get(h)
                if c is not None:
                    wr = mat[j, c]
                    if np.isfinite(wr):
                        v += float(wr) - 0.5; cnt += 1
            return v / max(cnt, 1)

        # incremental k=1..5: use first k picks in BP order (picks list order)
        for k in range(1, 6):
            diffs, ys, clus = [], [], []
            for idx, r in enumerate(g.itertuples(index=False)):
                j = gj[idx]
                if j < 0: continue
                bp = [int(x) for x in r.picks_blue][:k]
                br = [int(x) for x in r.picks_red][:k]
                bv, rv = gain_vec(bp, j), gain_vec(br, j)
                diffs.append(bv - rv); ys.append(float(r.blue_win)); clus.append(str(r.match_id))
            if len(set(ys)) < 2: continue
            y = np.array(ys); s = np.array(diffs)
            auc = roc_auc_score(y, s)
            ci = auc_ci(y, s, clus)
            report["incremental"].setdefault(bracket, {})[str(k)] = {
                "n": len(y), "auc": float(auc), "ci": ci,
            }
        b = report["incremental"][bracket]
        line = " ".join(f"{k}:{b[str(k)]['auc']:.3f}" for k in range(1, 6))
        print(f"[{bracket}] AUC by #picks (1..5): {line}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
