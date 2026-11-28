"""Draft value v1: P(camp1 wins | 10 picks, Elo, series state).

This is the first block of our own value model (not the in-game V12).  It answers
one question only:

    P(blue/camp1 wins | both final lineups, side, pre-series Elo, series state)

Target semantics (a data trap worth recording): in ``prematch_games_raw.jsonl``
``y`` is **team1's** win and ``picks1``/``picks2`` are **team1/team2** picks.
``camp1_is_team1`` only says which team is blue; do **not** flip the label or
the features by it.  Flipping only one side drops AUC to ~0.50.  For a
blue/camp1 model, swap both ``picks2 -> blue`` and ``y -> 1-y`` together.

Feature blocks
--------------
base    10 pick one-hots + Elo diff + year one-hot
series  base + game_no + series score diff + previous-game result
bans    series + 10 ban one-hots (kept as an ablation, not default)

Evaluation
----------
Time split, no leakage: train < 2026-01-01, validation 2026-01-01..2026-07-01
(used for C / calibration only), test 2026-07-01..2026-11-01.
Reports AUC / Brier / log loss, paired bootstrap of AUC vs base, and ECE.

Usage
-----
    python -I scripts/train_draft_value_v1.py
    python -I scripts/train_draft_value_v1.py --with-bans
"""

from __future__ import annotations
import os

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
SERIES = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_series_v2_features.csv"
OUT_JSON = ROOT / "reports/draft_value_v1.json"
OUT_MODEL = ROOT / "runs/draft_value_v1.joblib"


def hero_ids(value) -> list[int]:
    return [int(x["hero_id"]) for x in value] if isinstance(value, list) else []


def load_games() -> pd.DataFrame:
    g = pd.read_json(RAW, lines=True, dtype={"match_id": str})
    g["date"] = pd.to_datetime(g["date"], errors="coerce")
    for col, keep in (("bans1", 5), ("bans2", 5), ("picks1", 5), ("picks2", 5)):
        g[col] = g[col].map(hero_ids)
        g = g[g[col].map(len) == keep]
    g = g[g["date"] >= "2024-10-01"].copy()
    return g.sort_values(["match_id", "game_no"])


def build_matrix(g: pd.DataFrame, with_bans: bool = False):
    heroes = sorted({h for a, b in zip(g["picks1"], g["picks2"]) for h in a + b})
    hidx = {h: i for i, h in enumerate(heroes)}
    n = len(g)
    H = np.zeros((n, 2 * len(heroes)), dtype=np.float32)
    for i, (a, b) in enumerate(zip(g["picks1"], g["picks2"])):
        for h in a:
            H[i, hidx[h]] = 1.0
        for h in b:
            H[i, len(heroes) + hidx[h]] = 1.0

    # prematch_games_raw is TEAM-oriented: picks1/bans1 belong to team1, and y is
    # team1's win.  camp1_is_team1 only says which team is blue; it must not be
    # used to flip labels or features here.  (A camp-oriented model would swap
    # picks2->blue and y->1-y when camp1_is_team1 is false.)
    y = g["y"].astype(int).to_numpy()

    series = pd.read_csv(SERIES, dtype={"match_id": str}).set_index("match_id")
    elo = np.array(
        [float(series.loc[m, "elo_diff"]) if m in series.index else np.nan for m in g["match_id"]]
    )

    game_no = pd.to_numeric(g["game_no"], errors="coerce").to_numpy(dtype=float)
    s1 = pd.to_numeric(g["series_score1_before"], errors="coerce").to_numpy(dtype=float)
    s2 = pd.to_numeric(g["series_score2_before"], errors="coerce").to_numpy(dtype=float)
    score = s1 - s2
    prev = g["prev_game_win1"].astype(str).map({"True": 1.0, "False": 0.0, "None": np.nan}).to_numpy()
    prev = np.where(np.isfinite(prev), prev, 0.5)

    years = sorted(g["date"].dt.year.dropna().unique().tolist())
    Y = np.zeros((n, len(years)), dtype=np.float32)
    for i, yr in enumerate(g["date"].dt.year.to_numpy()):
        Y[i, years.index(yr)] = 1.0

    Xb = np.column_stack([H, elo, Y])
    Xs = np.column_stack([H, elo, Y, game_no, score, prev])
    X = Xs
    if with_bans:
        B = np.zeros((n, 2 * len(heroes)), dtype=np.float32)
        for i, (a, b) in enumerate(zip(g["bans1"], g["bans2"])):
            for h in a:
                if h in hidx:
                    B[i, hidx[h]] = 1.0
            for h in b:
                if h in hidx:
                    B[i, len(heroes) + hidx[h]] = 1.0
        X = np.column_stack([Xs, B])
    return np.nan_to_num(Xb), np.nan_to_num(Xs), np.nan_to_num(X), y, g


def auc_delta(base_prob, after_prob, y, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    deltas = []
    for _ in range(n_boot):
        s = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        deltas.append(roc_auc_score(y[s], after_prob[s]) - roc_auc_score(y[s], base_prob[s]))
    d = np.asarray(deltas)
    return {"delta": float(roc_auc_score(y, after_prob) - roc_auc_score(y, base_prob)),
            "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}


def ece(y, p, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def fit_block(X, y, tr, va, te, name: str) -> dict:
    best = None
    for C in (0.003, 0.01, 0.03, 0.1, 0.3):
        m = LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr])
        p = m.predict_proba(X[va])[:, 1]
        auc = roc_auc_score(y[va], p)
        if best is None or auc > best[0]:
            best = (auc, C, m)
    _, C, model = best
    p_va = model.predict_proba(X[va])[:, 1]
    calibrator = LogisticRegression(max_iter=1000).fit(p_va.reshape(-1, 1), y[va])
    p_te = calibrator.predict_proba(model.predict_proba(X[te])[:, 1].reshape(-1, 1))[:, 1]
    return {
        "name": name, "C": C, "n_train": int(tr.sum()), "n_test": int(te.sum()),
        "auc": float(roc_auc_score(y[te], p_te)),
        "brier": float(brier_score_loss(y[te], p_te)),
        "log_loss": float(log_loss(y[te], p_te)),
        "ece": ece(y[te], p_te),
        "_p": p_te,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--with-bans", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    args = ap.parse_args()

    g = load_games()
    Xb, Xs, X, y, g = build_matrix(g, args.with_bans)
    tr = (g["date"] < "2026-01-01").to_numpy()
    va = ((g["date"] >= "2026-01-01") & (g["date"] < "2026-07-01")).to_numpy()
    te = (g["date"] >= "2026-07-01").to_numpy()
    print(f"[data] games={len(g)} train={tr.sum()} val={va.sum()} test={te.sum()} "
          f"test_win={y[te].mean():.3f}")

    runs = {
        "base": fit_block(Xb, y, tr, va, te, "base"),
        "series": fit_block(Xs, y, tr, va, te, "series"),
    }
    if args.with_bans:
        runs["series+bans"] = fit_block(X, y, tr, va, te, "series+bans")

    base_p = runs["base"]["_p"]
    for k, r in runs.items():
        r["auc_vs_base"] = None if k == "base" else auc_delta(base_p, r["_p"], y[te])
        print(f"[{k:12s}] AUC {r['auc']:.4f}  Brier {r['brier']:.4f}  "
              f"LL {r['log_loss']:.4f}  ECE {r['ece']:.3f}"
              + (f"  ΔAUC {r['auc_vs_base']['delta']*100:+.2f}pp "
                 f"CI [{r['auc_vs_base']['ci95'][0]*100:+.2f},{r['auc_vs_base']['ci95'][1]*100:+.2f}]"
                 if r["auc_vs_base"] else ""))
        r.pop("_p")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "data": {"games": len(g), "train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()),
                 "test_win_rate": float(y[te].mean()), "with_bans": args.with_bans},
        "runs": runs,
        "notes": [
            "y is team1 win; picks1/picks2 and bans1/bans2 are team1/team2; no camp flip",
            "Elo from prematch_series_v2_features (team1 - team2)",
            "validation 2026-01..07 used only for C and Platt calibration",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {OUT_JSON}")


if __name__ == "__main__":
    main()
