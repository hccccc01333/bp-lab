"""Throw-away experiment: hero effects with Elo as a fixed offset.

Run:
    python scripts/experiment_offset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.models.outcome import FeatureSpec, build_matrix, metrics  # noqa: E402
from kplbp.paths import GAMES_PARQUET  # noqa: E402


def fit_offset_logistic(X, y, offset, lam=1.0, max_iter=800):
    n, p = X.shape
    Xb = sparse.hstack([np.ones((n, 1)), X], format="csr")
    y = np.asarray(y, dtype=float)
    offset = np.asarray(offset, dtype=float)

    def obj(b):
        z = Xb @ b + offset
        pr = expit(z)
        eps = 1e-9
        ll = np.sum(y * np.log(pr + eps) + (1 - y) * np.log(1 - pr + eps))
        reg = 0.5 * lam * np.sum(b[1:] ** 2)
        g = Xb.T @ (pr - y)
        g = np.asarray(g).ravel()
        g[1:] += lam * b[1:]
        return -ll + reg, g

    res = minimize(
        obj,
        np.zeros(Xb.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-10},
    )
    return res.x


def main():
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["year"] >= 2024)].copy()
    games = games[games["elo_diff_blue"].notna()].copy()
    train = games[games["date"] < "2026-01-01"].copy()
    calib = games[(games["date"] >= "2026-01-01") & (games["date"] < "2026-04-25")].copy()
    test = games[games["date"] >= "2026-04-25"].copy()

    pool = pd.concat([train, calib], ignore_index=True)
    counts = {}
    for row in pool.itertuples(index=False):
        for hid in list(row.picks_blue) + list(row.picks_red):
            counts[int(hid)] = counts.get(int(hid), 0) + 1
    hero_ids = sorted(counts)
    spec = FeatureSpec.fit(train, hero_ids=hero_ids, years=sorted(games["year"].unique()))
    H = len(hero_ids)

    def mat(df):
        return build_matrix(df, spec)[:, : 2 * H]

    Xtr, Xca, Xte = mat(train), mat(calib), mat(test)
    ytr = train["blue_win"].to_numpy()
    yca = calib["blue_win"].to_numpy()
    yte = test["blue_win"].to_numpy()

    def offset_of(df):
        elo = df["elo_diff_blue"].to_numpy(dtype=float)
        return logit(expit(elo / 400.0 * np.log(10.0)))

    otr, oca, ote = offset_of(train), offset_of(calib), offset_of(test)

    for lam in [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]:
        b = fit_offset_logistic(Xtr, ytr, otr, lam=lam)
        p_ca = expit(b[0] + np.asarray(Xca @ b[1:]).ravel() + oca)
        p_te = expit(b[0] + np.asarray(Xte @ b[1:]).ravel() + ote)
        mca = metrics(yca, p_ca)
        mte = metrics(yte, p_te)
        print(
            f"lam={lam:6.1f} calib ll={mca['log_loss']:.4f} auc={mca['auc']:.4f} "
            f"| test ll={mte['log_loss']:.4f} auc={mte['auc']:.4f} ece={mte['ece_10']:.4f}"
        )

    # Best-ish model, inspect hero effects.
    b = fit_offset_logistic(Xtr, ytr, otr, lam=3.0)
    coef = b[1 : 1 + H]  # blue-side coefficients (red side shares opposite)
    # The design has separate blue and red blocks; combine them as blue - red.
    coef_blue = b[1 : 1 + H]
    coef_red = b[1 + H : 1 + 2 * H]
    effect = coef_blue - coef_red
    rows = []
    for i, hid in enumerate(hero_ids):
        rows.append({"hero_id": hid, "effect": float(effect[i]), "n": counts[hid]})
    eff = pd.DataFrame(rows).sort_values("effect", ascending=False)
    print("\nTop 10 positive hero effects (log-odds, blue minus red):")
    print(eff.head(10).to_string(index=False))
    print("\nTop 10 negative:")
    print(eff.tail(10).to_string(index=False))
    print(f"\nintercept={b[0]:.4f}  n_heroes={H}")


if __name__ == "__main__":
    main()
