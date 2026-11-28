"""Train the in-era simulator used by RL.

Unlike ``train_outcome.py`` (which measures future-season generalisation), this
script uses all 5-ban games and holds out 20% of *series* for calibration.
The resulting bootstrap ensemble is the training environment's referee; the
time-split ensemble from ``train_outcome.py`` is kept as an independent judge.

Usage:
    python scripts/train_outcome_full.py --boot 6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.models.outcome import (  # noqa: E402
    CalibratedModel,
    FeatureSpec,
    OutcomeEnsemble,
    PlattCalibrator,
    build_matrix,
    fit_lgbm,
    fit_linear,
    metrics,
)
from kplbp.paths import GAMES_PARQUET, MODELS_DIR, REPORTS_DIR, ensure_dirs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=GAMES_PARQUET)
    parser.add_argument("--boot", type=int, default=6)
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    ensure_dirs()
    games = pd.read_parquet(args.data)
    games = games[(games["ban_count"] == 5) & (games["year"] >= 2024)].copy()
    games = games[games["elo_diff_blue"].notna()].copy()

    series_order = (
        games.groupby("match_id")["date"].min().sort_values().index.tolist()
    )
    cut = int(len(series_order) * 0.8)
    train_ids = set(series_order[:cut])
    calib_ids = set(series_order[cut:])
    train = games[games["match_id"].isin(train_ids)].copy()
    calib = games[games["match_id"].isin(calib_ids)].copy()
    by_series = {mid: g for mid, g in games.groupby("match_id")}
    print(
        f"[full] train series={len(train_ids)} games={len(train)} | "
        f"calib series={len(calib_ids)} games={len(calib)}"
    )

    counts: dict[int, int] = {}
    for row in pd.concat([train, calib], ignore_index=True).itertuples(index=False):
        for hid in list(row.picks_blue) + list(row.picks_red):
            counts[int(hid)] = counts.get(int(hid), 0) + 1
    hero_ids = sorted(counts)
    spec = FeatureSpec.fit(train, hero_ids=hero_ids, years=sorted(games["year"].unique()))

    Xtr = build_matrix(train, spec)
    ytr = train["blue_win"].to_numpy()
    Xca = build_matrix(calib, spec)
    yca = calib["blue_win"].to_numpy()

    models: list[CalibratedModel] = []
    linear = fit_linear(Xtr, ytr, C=0.03)
    models.append(
        CalibratedModel(
            name="linear",
            estimator=linear,
            calibrator=PlattCalibrator().fit(linear.predict_proba(Xca)[:, 1], yca),
        )
    )

    rng = np.random.default_rng(args.seed)
    for b in range(args.boot):
        sample_ids = rng.choice(np.asarray(series_order[:cut], dtype=object), size=cut, replace=True)
        boot = pd.concat([by_series[mid] for mid in sample_ids], ignore_index=True)
        Xb = build_matrix(boot, spec)
        yb = boot["blue_win"].to_numpy()
        gbm = fit_lgbm(Xb, yb, n_estimators=args.trees, learning_rate=0.02)
        models.append(
            CalibratedModel(
                name=f"lgbm_boot{b}",
                estimator=gbm,
                calibrator=PlattCalibrator().fit(gbm.predict_proba(Xca)[:, 1], yca),
            )
        )
        print(f"[full] bootstrap {b + 1}/{args.boot}")

    ensemble = OutcomeEnsemble(spec=spec, models=models)
    p = ensemble.predict_proba(Xca)
    std = ensemble.predict_std(Xca)
    m = metrics(yca, p)
    m["mean_std"] = float(std.mean())
    print(
        f"[full] calib log_loss={m['log_loss']:.4f} brier={m['brier']:.4f} "
        f"auc={m['auc']:.4f} ece={m['ece_10']:.4f} mean_std={m['mean_std']:.4f}"
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ensemble.save(MODELS_DIR / "outcome_ensemble_full.joblib")
    spec.save(MODELS_DIR / "feature_spec_full.json")
    (REPORTS_DIR / "outcome_full_metrics.json").write_text(
        json.dumps(
            {
                "n_models": len(models),
                "trees": args.trees,
                "train_games": len(train),
                "calib_games": len(calib),
                "train_series": len(train_ids),
                "calib_series": len(calib_ids),
                "metrics": m,
                "hero_pool": len(spec.hero_ids),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[full] wrote {MODELS_DIR / 'outcome_ensemble_full.joblib'}")


if __name__ == "__main__":
    main()
