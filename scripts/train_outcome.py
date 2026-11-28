"""Train and evaluate the lineup win-probability simulator.

Split (chronological, no leakage):

    train : 2024-10-02 .. 2025-12-31   (5-ban era, pre-2026)
    calib : 2026-01-01 .. 2026-04-24   (2026 spring)
    test  : 2026-04-25 .. 2026-10-27   (challenger cup, summer, annual finals)

The test season is never used for fitting or calibration.  The script writes a
joblib artifact consumed by the draft environment.

Usage:
    python scripts/train_outcome.py
    python scripts/train_outcome.py --quick
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.models.outcome import (  # noqa: E402
    CalibratedModel,
    FeatureSpec,
    OutcomeEnsemble,
    PlattCalibrator,
    build_matrix,
    expected_calibration_error,
    fit_lgbm,
    fit_linear,
    metrics,
    reliability_table,
)
from kplbp.paths import GAMES_PARQUET, MODELS_DIR, REPORTS_DIR, ensure_dirs  # noqa: E402


def _split(games: pd.DataFrame, train_end: str, calib_end: str):
    train = games[games["date"] < train_end].copy()
    calib = games[(games["date"] >= train_end) & (games["date"] < calib_end)].copy()
    test = games[games["date"] >= calib_end].copy()
    return train, calib, test


def _series_holdout(games: pd.DataFrame, frac: float = 0.8):
    """Split a training frame by series, keeping the last (1-frac) as holdout."""
    order = (
        games.groupby("match_id")["date"].min().sort_values().index.tolist()
    )
    cut = max(1, int(len(order) * frac))
    fit_ids = set(order[:cut])
    val_ids = set(order[cut:])
    return games[games["match_id"].isin(fit_ids)], games[games["match_id"].isin(val_ids)]


def _sample_weights(frame: pd.DataFrame, enabled: bool) -> np.ndarray | None:
    if not enabled or "sample_weight" not in frame.columns:
        return None
    return frame["sample_weight"].to_numpy(dtype=float)


def _fit_ensemble(
    train: pd.DataFrame,
    calib: pd.DataFrame,
    spec: FeatureSpec,
    quick: bool,
    weighted: bool = False,
) -> tuple[OutcomeEnsemble, dict]:
    X_train = build_matrix(train, spec)
    y_train = train["blue_win"].to_numpy()
    X_calib = build_matrix(calib, spec)
    y_calib = calib["blue_win"].to_numpy()
    w_train = _sample_weights(train, weighted)

    # --- linear model -----------------------------------------------------
    linear = fit_linear(X_train, y_train, C=0.03, sample_weight=w_train)
    p_linear_calib = linear.predict_proba(X_calib)[:, 1]
    linear_cal = CalibratedModel(
        name="linear",
        estimator=linear,
        calibrator=PlattCalibrator().fit(p_linear_calib, y_calib),
    )

    # --- LightGBM ---------------------------------------------------------
    # Early stopping uses a series-level holdout *inside train*, never calib.
    inner_fit, inner_val = _series_holdout(train, 0.8)
    X_if = build_matrix(inner_fit, spec)
    y_if = inner_fit["blue_win"].to_numpy()
    X_iv = build_matrix(inner_val, spec)
    y_iv = inner_val["blue_win"].to_numpy()
    n_estimators = 300 if quick else 1200
    early = fit_lgbm(
        X_if,
        y_if,
        X_iv,
        y_iv,
        n_estimators=n_estimators,
        learning_rate=0.03 if quick else 0.02,
        sample_weight=_sample_weights(inner_fit, weighted),
        eval_sample_weight=_sample_weights(inner_val, weighted),
    )
    best_iter = getattr(early, "best_iteration_", None) or n_estimators
    gbm = fit_lgbm(
        X_train,
        y_train,
        n_estimators=int(best_iter),
        learning_rate=0.03 if quick else 0.02,
        sample_weight=w_train,
    )
    p_gbm_calib = gbm.predict_proba(X_calib)[:, 1]
    gbm_cal = CalibratedModel(
        name="lgbm",
        estimator=gbm,
        calibrator=PlattCalibrator().fit(p_gbm_calib, y_calib),
    )

    ensemble = OutcomeEnsemble(spec=spec, models=[linear_cal, gbm_cal])
    info = {
        "lgbm_best_iteration": int(best_iter),
        "train_rows": int(len(train)),
        "calib_rows": int(len(calib)),
    }
    return ensemble, info


def _evaluate(name: str, y: np.ndarray, p: np.ndarray) -> dict:
    m = metrics(y, p)
    m["name"] = name
    return m


def _plot_calibration(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "--", color="#999999", label="perfect")
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for (name, (y, p)), color in zip(curves.items(), colors):
        table = reliability_table(y, p, 10)
        ax.plot(table["mean_p"], table["mean_y"], marker="o", color=color, label=name)
    ax.set_xlabel("Predicted P(blue wins)")
    ax.set_ylabel("Observed win rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_metrics(table: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col in zip(axes, ["log_loss", "brier"]):
        table.sort_values(col).plot.barh(x="name", y=col, ax=ax, legend=False, color="#4c72b0")
        ax.set_title(col)
        ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=GAMES_PARQUET)
    parser.add_argument("--train-end", default="2026-01-01")
    parser.add_argument("--calib-end", default="2026-04-25")
    parser.add_argument("--quick", action="store_true", help="fewer trees, faster smoke test")
    parser.add_argument("--min-train-picks", type=int, default=1)
    parser.add_argument("--weighted", action="store_true", help="use sample_weight column when fitting")
    args = parser.parse_args()

    ensure_dirs()
    games = pd.read_parquet(args.data)
    games = games[(games["ban_count"] == 5) & (games["year"] >= 2024)].copy()
    games = games[games["elo_diff_blue"].notna()].copy()
    print(f"[outcome] 5-ban games: {len(games):,}, series: {games['match_id'].nunique():,}")

    train, calib, test = _split(games, args.train_end, args.calib_end)
    if min(len(train), len(calib), len(test)) < 100:
        raise SystemExit(
            f"split too small: train={len(train)}, calib={len(calib)}, test={len(test)}"
        )
    print(
        f"[outcome] train={len(train):,} ({train['date'].min().date()}..{train['date'].max().date()}) "
        f"calib={len(calib):,} ({calib['date'].min().date()}..{calib['date'].max().date()}) "
        f"test={len(test):,} ({test['date'].min().date()}..{test['date'].max().date()})"
    )

    # Hero pool: all heroes seen in train + calib.  Hero mapping is label-free,
    # but we keep test-only heroes out of the simulator action space so the
    # agent cannot exploit a hero with zero training evidence.
    pool_games = pd.concat([train, calib], ignore_index=True)
    counts = {}
    for row in pool_games.itertuples(index=False):
        for hid in list(row.picks_blue) + list(row.picks_red):
            counts[int(hid)] = counts.get(int(hid), 0) + 1
    hero_ids = sorted(h for h, c in counts.items() if c >= args.min_train_picks)
    spec = FeatureSpec.fit(train, hero_ids=hero_ids, years=sorted(games["year"].unique()))
    print(f"[outcome] hero pool: {len(spec.hero_ids)} heroes with >={args.min_train_picks} picks")

    ensemble, info = _fit_ensemble(train, calib, spec, args.quick, weighted=args.weighted)
    print(f"[outcome] {info}")

    results = []
    for name, split in (("calib", calib), ("test", test)):
        X = build_matrix(split, spec)
        y = split["blue_win"].to_numpy()

        base = np.full(len(y), train["blue_win"].mean())
        # Elo-only baseline.
        from sklearn.linear_model import LogisticRegression

        elo_train = train[["elo_diff_blue"]].to_numpy()
        elo_model = LogisticRegression(C=1.0, max_iter=1000).fit(elo_train, train["blue_win"])
        p_elo = elo_model.predict_proba(split[["elo_diff_blue"]].to_numpy())[:, 1]
        # Picks-only baseline uses the same hero block, no context.  It is
        # fitted on train, never on the evaluation split.
        H2 = 2 * len(spec.hero_ids)
        picks_model = fit_linear(
            build_matrix(train, spec)[:, :H2], train["blue_win"].to_numpy(), C=0.03
        )
        p_picks = picks_model.predict_proba(X[:, :H2])[:, 1]

        p_ens = ensemble.predict_proba(X)
        preds = {
            "base_rate": base,
            "elo_only": p_elo,
            "picks_only": p_picks,
            "linear": ensemble.models[0].predict_proba(X),
            "lgbm": ensemble.models[1].predict_proba(X),
            "ensemble": p_ens,
        }
        for name_m, p in preds.items():
            m = _evaluate(name_m, y, p)
            m["split"] = name
            results.append(m)

        std = ensemble.predict_std(X)
        print(
            f"[{name}] ensemble log_loss={metrics(y, p_ens)['log_loss']:.4f} "
            f"brier={metrics(y, p_ens)['brier']:.4f} auc={metrics(y, p_ens)['auc']:.4f} "
            f"ece={metrics(y, p_ens)['ece_10']:.4f} mean_std={std.mean():.4f}"
        )

    metrics_df = pd.DataFrame(results)
    print(metrics_df.to_string(index=False))

    # Artifacts.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ensemble.save(MODELS_DIR / "outcome_ensemble.joblib")
    spec.save(MODELS_DIR / "feature_spec.json")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(REPORTS_DIR / "outcome_metrics.csv", index=False)
    (REPORTS_DIR / "outcome_metrics.json").write_text(
        json.dumps(
            {
                "config": {
                    "train_end": args.train_end,
                    "calib_end": args.calib_end,
                    "hero_pool": len(spec.hero_ids),
                    "quick": args.quick,
                },
                "split": {
                    "train": [str(train["date"].min()), str(train["date"].max()), len(train)],
                    "calib": [str(calib["date"].min()), str(calib["date"].max()), len(calib)],
                    "test": [str(test["date"].min()), str(test["date"].max()), len(test)],
                },
                "metrics": results,
                "lgbm_best_iteration": info["lgbm_best_iteration"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Calibration curves on test.
    X_test = build_matrix(test, spec)
    y_test = test["blue_win"].to_numpy()
    _plot_calibration(
        {
            "picks_only": (y_test, picks_model.predict_proba(X_test[:, :H2])[:, 1]),
            "linear": (y_test, ensemble.models[0].predict_proba(X_test)),
            "lgbm": (y_test, ensemble.models[1].predict_proba(X_test)),
            "ensemble": (y_test, ensemble.predict_proba(X_test)),
        },
        REPORTS_DIR / "figures" / "calibration_test.png",
        "Calibration on 2026 test season",
    )
    _plot_metrics(
        metrics_df[metrics_df["split"] == "test"],
        REPORTS_DIR / "figures" / "outcome_metrics.png",
    )

    # Hero effects from the linear model (sanity check, not causal claims).
    coefs = ensemble.models[0].estimator.coef_[0]
    H = len(spec.hero_ids)
    rows = []
    for i, hid in enumerate(spec.hero_ids):
        rows.append(
            {
                "hero_id": hid,
                "blue_coef": float(coefs[i]),
                "red_coef": float(coefs[H + i]),
                "n_picks_train": counts.get(hid, 0),
            }
        )
    hero_effects = pd.DataFrame(rows).sort_values("blue_coef", ascending=False)
    hero_effects.to_csv(REPORTS_DIR / "hero_effects.csv", index=False)

    # Per-league test metrics.
    per_league = []
    for lid, g in test.groupby("league_id"):
        Xg = build_matrix(g, spec)
        yg = g["blue_win"].to_numpy()
        pg = ensemble.predict_proba(Xg)
        m = metrics(yg, pg)
        m["league_id"] = lid
        m["n"] = len(g)
        per_league.append(m)
    pd.DataFrame(per_league).to_csv(REPORTS_DIR / "outcome_by_league.csv", index=False)

    print(f"[outcome] wrote {MODELS_DIR / 'outcome_ensemble.joblib'}")
    print(f"[outcome] wrote {REPORTS_DIR / 'outcome_metrics.csv'}")


if __name__ == "__main__":
    main()
