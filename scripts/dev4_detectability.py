"""Development point 4: inject a known effect and measure recovery rate.

Question: given the sample and design we actually have, how large does a true
resource effect have to be before our pipeline can reliably detect it?  This is
the detectability threshold / minimum detectable effect (MDE) that must be kept
in mind when interpreting the null and positive results in development 1.

DGP (linear probability, matching the estimator):
    y_sim = p0_i + delta * d_i + eps_i
where p0_i is the fitted null probability (controls only, no budget), d_i is the
standardised budget difference, and eps_i is a wild-cluster bootstrap of the
real null residuals (preserves within-series error correlation).

For each delta we run R replicates of the full series-FE estimator and record:
  * detection rate  = P(significant at 5%, correct sign)
  * recovery ratio  = mean(beta_hat)/delta
  * false-positive rate at delta=0 should be ~5%

The MDE is the smallest delta whose detection rate reaches 80%.

Usage
-----
    python scripts/dev4_detectability.py --metric presence --reps 300
    python scripts/dev4_detectability.py --metric win_rate --reps 300
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import dev1_series_resource_value as d1

ROOT = Path(__file__).resolve().parents[1]


def fit_within(y: np.ndarray, X: np.ndarray, s: np.ndarray, n_s: int):
    """Series-FE within estimator with analytic cluster-robust SE."""
    yd = y.astype(float).copy()
    Xd = X.astype(float).copy()
    for j in range(Xd.shape[1]):
        Xd[:, j] -= np.bincount(s, weights=Xd[:, j], minlength=n_s)[s]
    yd -= np.bincount(s, weights=yd, minlength=n_s)[s]
    xtx = Xd.T @ Xd
    inv = np.linalg.pinv(xtx)
    beta = inv @ (Xd.T @ yd)
    r = yd - Xd @ beta
    meat = np.zeros_like(xtx)
    for i in np.unique(s):
        m = s == i
        g = Xd[m].T @ r[m]
        meat += np.outer(g, g)
    n, k = Xd.shape
    corr = n_s / max(n_s - 1, 1) * (n - 1) / (n - k)
    cov = corr * inv @ meat @ inv
    se = np.sqrt(np.diag(cov))
    return beta, se


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metric", choices=["presence", "win_rate"], default="presence")
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--boot", type=int, default=0, help="kept for CLI compatibility")
    args = ap.parse_args()

    obj = d1.build_design(argparse.Namespace(
        metric=args.metric, bracket="赛事", min_year=0, bo=0, game_min=2, game_max=99,
        lag_days=2))
    df = obj["df"].reset_index(drop=True)
    y = df["y"].to_numpy(float)
    X = df[d1.COLS].to_numpy(float, copy=True)
    s = df["s"].to_numpy(int)
    n_s = int(s.max()) + 1
    n = len(df)

    # standardise d = budget column so delta is "per SD", exactly as in dev1
    dcol = 0
    sd = X[:, dcol].std()
    X[:, dcol] = X[:, dcol] / sd

    # null model: controls only (no budget) -> p0 and residuals
    X0 = X[:, 1:]
    beta0 = np.linalg.lstsq(X0, y, rcond=None)[0]
    p0 = X0 @ beta0
    resid0 = y - p0
    # DO NOT cluster-centre: the between-series variation in the residuals is
    # exactly what makes the cluster-robust SE realistic.  Wild cluster
    # bootstrap flips the whole cluster's residual vector by one sign.

    deltas = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10]
    rng = np.random.default_rng(20261119)
    series_present = np.unique(s)
    # pre-draw wild weights per replicate x series (efficient)
    wild = rng.choice([-1.0, 1.0], size=(args.reps, n_s))
    out = []
    for delta in deltas:
        betas, ses = [], []
        for r in range(args.reps):
            eps = resid0 * wild[r][s]
            ysim = p0 + delta * X[:, dcol] + eps
            b, se = fit_within(ysim, X, s, n_s)
            betas.append(b[dcol]); ses.append(se[dcol])
        betas = np.asarray(betas); ses = np.asarray(ses)
        sig = (betas > 1.96 * ses) & (betas > 0)
        rec = {
            "delta": delta,
            "detection_rate": float(sig.mean()),
            "mean_beta": float(betas.mean()),
            "sd_beta": float(betas.std(ddof=1)),
            "median_se": float(np.median(ses)),
            "recovery_ratio": (float(betas.mean() / delta) if delta else None),
            "fpr": float(sig.mean()) if delta == 0 else None,
        }
        out.append(rec)
        print(f"delta={delta:6.3f}  detect={rec['detection_rate']:.3f}  "
              f"mean b={rec['mean_beta']:+.4f}  medSE={rec['median_se']:.4f}  "
              f"recovery={rec['recovery_ratio']}")

    mde = next((r["delta"] for r in out if r["detection_rate"] >= 0.8), None)
    print(f"\nMDE (80% power) = {mde}")

    payload = {"metric": args.metric, "reps": args.reps, "n": n, "n_series": n_s,
               "sd_budget_raw": float(sd), "mde_80": mde, "grid": out}
    out_json = ROOT / f"reports/dev4_detectability_{args.metric}.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
