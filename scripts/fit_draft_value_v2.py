"""Fit the v2 draft-value model with a bootstrap ensemble and save a scorer.

Feature layout (must match ``src/kplbp/models/draft_value.py``):

    [ hero one-hot team1 (H) | hero one-hot team2 (H) | year one-hot (Y) |
      elo/400 | game_no | score_diff | prev_win | player z-scores (45) ]

Bootstrap ensemble gives ``p`` (mean, Platt-calibrated on validation) and
``sigma`` (std across resamples).  ``sigma`` is the uncertainty the RL reward
would use as ``p - beta * sigma``.

Outputs
-------
runs/draft_value_v2_boot.npz
reports/draft_value_v2_boot.json

Usage
-----
    python -I scripts/fit_draft_value_v2.py
"""

from __future__ import annotations
import os

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train_draft_value_v2_players import build_rows, ece  # noqa: E402

RAW = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
OUT_NPZ = ROOT / "runs/draft_value_v2_boot.npz"
OUT_JSON = ROOT / "reports/draft_value_v2_boot.json"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main() -> None:
    df, hero_ids, hero_pos = build_rows(
        RAW, ROOT / "data/processed/games.parquet", ROOT / "data/processed/heroes.parquet", "2026-11-01")
    tr = (df["date"] < "2026-01-01").to_numpy()
    va = ((df["date"] >= "2026-01-01") & (df["date"] < "2026-02-01")).to_numpy()
    te = (df["date"] >= "2026-02-01").to_numpy()
    y = df["y"].to_numpy()
    print(f"[split] train={tr.sum()} val={va.sum()} test={te.sum()}", flush=True)

    H = len(hero_ids)
    years = sorted(df["year"].unique())
    yi = {v: i for i, v in enumerate(years)}
    rr, cc, vv = [], [], []
    for i, row in enumerate(df.itertuples(index=False)):
        for h in row.picks1:
            rr.append(i); cc.append(hero_pos[h]); vv.append(1.0)
        for h in row.picks2:
            rr.append(i); cc.append(H + hero_pos[h]); vv.append(1.0)
        rr.append(i); cc.append(2 * H + yi[row.year]); vv.append(1.0)
        rr.append(i); cc.append(2 * H + len(years)); vv.append(row.elo / 400.0)
    base = sparse.csr_matrix((vv, (rr, cc)), shape=(len(df), 2 * H + len(years) + 1))
    series = df[["game_no", "score", "prev"]].to_numpy(dtype=np.float32)
    player = np.asarray(df["player"].tolist(), dtype=np.float32)
    mu, sd = player[tr].mean(0), player[tr].std(0)
    sd[sd < 1e-6] = 1.0
    player = (player - mu) / sd
    X = sparse.hstack([base, sparse.csr_matrix(series), sparse.csr_matrix(player)], format="csr")
    X = X.tocsr()
    print(f"[features] dim={X.shape[1]}", flush=True)

    best = None
    for C in (0.003, 0.01, 0.03, 0.1):
        m = LogisticRegression(C=C, max_iter=4000).fit(X[tr], y[tr])
        a = roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
        if best is None or a > best[0]:
            best = (a, C)
    _, C = best
    print(f"[C] {C}", flush=True)

    rng = np.random.default_rng(42)
    coefs, intercepts = [], []
    p_va_boot, p_te_boot = [], []
    idx_tr = np.flatnonzero(tr)
    for b in range(30):
        take = rng.choice(idx_tr, len(idx_tr), replace=True)
        m = LogisticRegression(C=C, max_iter=4000).fit(X[take], y[take])
        coefs.append(m.coef_[0].astype(np.float32))
        intercepts.append(float(m.intercept_[0]))
        p_va_boot.append(m.predict_proba(X[va])[:, 1])
        p_te_boot.append(m.predict_proba(X[te])[:, 1])
    p_va = np.mean(p_va_boot, axis=0)
    p_te = np.mean(p_te_boot, axis=0)
    sigma = np.std(p_te_boot, axis=0)

    cal = LogisticRegression(max_iter=1000).fit(p_va.reshape(-1, 1), y[va])
    p_cal = cal.predict_proba(p_te.reshape(-1, 1))[:, 1]
    a = float(cal.coef_[0][0]); b = float(cal.intercept_[0])

    err = np.abs(p_cal - y[te])
    report = {
        "split": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
        "C": C, "bootstrap": 30,
        "test": {
            "auc": float(roc_auc_score(y[te], p_cal)),
            "brier": float(brier_score_loss(y[te], p_cal)),
            "log_loss": float(log_loss(y[te], p_cal)),
            "ece": ece(y[te], p_cal),
            "mean_sigma": float(sigma.mean()),
            "p95_sigma": float(np.quantile(sigma, 0.95)),
            "corr_sigma_abs_err": float(np.corrcoef(sigma, err)[0, 1]),
        },
        "uncertainty": {},
    }
    # does sigma rank the large errors?
    big = (err > 0.30).astype(int)
    if big.sum() > 10:
        report["uncertainty"]["auc_sigma_big_error"] = float(roc_auc_score(big, sigma))
    q = np.quantile(sigma, [0.25, 0.75])
    lo = sigma <= q[0]; hi = sigma >= q[1]
    report["uncertainty"]["big_error_rate_low_sigma"] = float(big[lo].mean())
    report["uncertainty"]["big_error_rate_high_sigma"] = float(big[hi].mean())
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        coef=np.asarray(coefs, dtype=np.float32), intercept=np.asarray(intercepts, dtype=np.float32),
        platt=np.asarray([a, b], dtype=np.float64), mu=mu.astype(np.float64), sd=sd.astype(np.float64),
        hero_ids=np.asarray(hero_ids, dtype=np.int64), years=np.asarray(years, dtype=np.int64),
        layout=np.asarray(["hero1|hero2|year|elo|series|player45"]),
    )
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] {OUT_NPZ}")


if __name__ == "__main__":
    main()
