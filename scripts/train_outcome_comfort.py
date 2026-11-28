"""Train a comfort-aware outcome simulator (ablation vs the base features).

Same protocol as train_outcome_full (all 5-ban games 2024+, 80/20 series
split, bootstrap ensemble + Platt calibration), with one addition: 6 numeric
comfort features per game -- blue/red [mean, max, min] of the five starters'
as-of-date mastery (share of prior games) on the heroes they are playing.

Outputs both ensembles on the identical split so the calibration metrics
answer "does comfort add signal the comp one-hots don't already carry?":

    data/models/outcome_ensemble_comfort.joblib   (spec.n_comfort_features=6)
    reports/outcome_comfort_metrics.json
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

COMFORT = Path("data/processed/comfort_features.json")


def comfort_matrix(games: pd.DataFrame, cmap: dict) -> np.ndarray:
    X = np.zeros((len(games), 6), dtype=float)
    for i, row in enumerate(games.itertuples(index=False)):
        vals = cmap.get(f"{row.match_id}|{int(row.game_no)}")
        if vals is not None:
            X[i] = vals
    return X


def train_ensemble(train, calib, spec_args, comfort_tr, comfort_ca, boot, trees, seed,
                   series_order, by_series, comfort_by_series, cut):
    spec = FeatureSpec.fit(train, comfort=comfort_tr, **spec_args)
    ytr = train["blue_win"].to_numpy()
    yca = calib["blue_win"].to_numpy()
    Xtr = build_matrix(train, spec, comfort=comfort_tr)
    Xca = build_matrix(calib, spec, comfort=comfort_ca)
    linear = fit_linear(Xtr, ytr, C=0.03)
    models = [
        CalibratedModel(
            name="linear", estimator=linear,
            calibrator=PlattCalibrator().fit(linear.predict_proba(Xca)[:, 1], yca),
        )
    ]
    rng = np.random.default_rng(seed)
    for b in range(boot):
        sample_ids = rng.choice(np.asarray(series_order[:cut], dtype=object), size=cut, replace=True)
        boot_df = pd.concat([by_series[mid] for mid in sample_ids], ignore_index=True)
        comfort_b = None if comfort_by_series is None else np.concatenate(
            [comfort_by_series[mid] for mid in sample_ids], axis=0
        )
        Xb = build_matrix(boot_df, spec, comfort=comfort_b)
        yb = boot_df["blue_win"].to_numpy()
        gbm = fit_lgbm(Xb, yb, n_estimators=trees, learning_rate=0.02)
        models.append(
            CalibratedModel(
                name=f"lgbm_boot{b}", estimator=gbm,
                calibrator=PlattCalibrator().fit(gbm.predict_proba(Xca)[:, 1], yca),
            )
        )
    ens = OutcomeEnsemble(spec=spec, models=models)
    p = ens.predict_proba(Xca)
    return ens, metrics(yca, p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boot", type=int, default=4)
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    ensure_dirs()
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["year"] >= 2024)].copy()
    games = games[games["elo_diff_blue"].notna()].copy()
    cmap = json.loads(COMFORT.read_text(encoding="utf-8"))
    comfort = comfort_matrix(games, cmap)
    print(f"[comfort] games={len(games)} comfort_coverage={float((comfort[:, 0] > 0).mean()):.3f}", flush=True)

    series_order = games.groupby("match_id")["date"].min().sort_values().index.tolist()
    cut = int(len(series_order) * 0.8)
    train_ids = set(series_order[:cut])
    calib_ids = set(series_order[cut:])
    train = games[games["match_id"].isin(train_ids)].copy()
    calib = games[games["match_id"].isin(calib_ids)].copy()
    tr_mask = games["match_id"].isin(train_ids).to_numpy()
    comfort_tr = comfort[tr_mask]
    comfort_ca = comfort[~tr_mask]
    print(f"[split] train={len(train)} calib={len(calib)}", flush=True)

    counts: dict[int, int] = {}
    for row in games.itertuples(index=False):
        for hid in list(row.picks_blue) + list(row.picks_red):
            counts[int(hid)] = counts.get(int(hid), 0) + 1
    hero_ids = sorted(counts)
    spec_args = {"hero_ids": hero_ids, "years": sorted(games["year"].unique())}

    by_series = {mid: g for mid, g in games.groupby("match_id")}
    label_to_pos = {idx: i for i, idx in enumerate(games.index)}
    comfort_by_series = {
        mid: comfort[[label_to_pos[i] for i in g.index]] for mid, g in by_series.items()
    }

    base_ens, base_m = train_ensemble(
        train, calib, spec_args, None, None, args.boot, args.trees, args.seed,
        series_order, by_series, None, cut,
    )
    print(f"[base]    log_loss={base_m['log_loss']:.4f} auc={base_m['auc']:.4f}", flush=True)
    com_ens, com_m = train_ensemble(
        train, calib, spec_args, comfort_tr, comfort_ca, args.boot, args.trees, args.seed,
        series_order, by_series, comfort_by_series, cut,
    )
    print(f"[comfort] log_loss={com_m['log_loss']:.4f} auc={com_m['auc']:.4f}", flush=True)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    com_ens.save(MODELS_DIR / "outcome_ensemble_comfort.joblib")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "outcome_comfort_metrics.json").write_text(
        json.dumps({"base": base_m, "comfort": com_m,
                    "comfort_features": 6,
                    "boot": args.boot, "trees": args.trees},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[out] {MODELS_DIR / 'outcome_ensemble_comfort.joblib'}")


if __name__ == "__main__":
    main()
