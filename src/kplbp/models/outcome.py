"""Lineup win-probability model.

The model answers one question:

    P(blue team wins | both final lineups, side, pre-series Elo, era)

It deliberately does **not** use bans: bans only matter through the picks they
prevent.  This keeps the simulator a function of the final 5v5 lineup, which is
what the RL environment needs.

Feature layout
--------------
``[blue hero indicators | red hero indicators | elo_diff | game_index |
series_score_diff | year one-hot]``

Hero indicators are left unscaled; numeric context is standardized.  The model
is intentionally small and regularized because the modern 5-ban era has only
~3.5k games and ~120 heroes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import lightgbm as lgb
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

NUMERIC_FEATURES = ["elo_diff", "game_index", "series_score_diff"]


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------


@dataclass
class FeatureSpec:
    """Fixed mapping from hero id / year to feature columns."""

    hero_ids: list[int]
    years: list[int]
    numeric_mean: list[float] = field(default_factory=list)
    numeric_std: list[float] = field(default_factory=list)
    n_comfort_features: int = 0

    @property
    def n_hero_features(self) -> int:
        return 2 * len(self.hero_ids)

    @property
    def n_numeric(self) -> int:
        return len(NUMERIC_FEATURES) + self.n_comfort_features

    @property
    def n_year_features(self) -> int:
        return len(self.years)

    @property
    def n_features(self) -> int:
        return self.n_hero_features + self.n_numeric + self.n_year_features

    def to_dict(self) -> dict:
        return {
            "hero_ids": self.hero_ids,
            "years": self.years,
            "numeric_mean": self.numeric_mean,
            "numeric_std": self.numeric_std,
            "n_comfort_features": self.n_comfort_features,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureSpec":
        return cls(**d)

    @classmethod
    def fit(
        cls,
        games: pd.DataFrame,
        hero_ids: Sequence[int] | None = None,
        years: Sequence[int] | None = None,
        comfort: np.ndarray | None = None,
    ) -> "FeatureSpec":
        if hero_ids is None:
            heroes: set[int] = set()
            for row in games.itertuples(index=False):
                heroes.update(row.picks_blue)
                heroes.update(row.picks_red)
            hero_ids = sorted(heroes)
        if years is None:
            years = sorted(int(y) for y in games["year"].unique())
        numeric = _numeric_context(games)
        if comfort is not None:
            numeric = np.hstack([numeric, comfort])
        mean = numeric.mean(axis=0)
        std = numeric.std(axis=0)
        std[std < 1e-8] = 1.0
        return cls(
            hero_ids=[int(h) for h in hero_ids],
            years=[int(y) for y in years],
            numeric_mean=[float(x) for x in mean],
            numeric_std=[float(x) for x in std],
            n_comfort_features=0 if comfort is None else int(comfort.shape[1]),
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "FeatureSpec":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _numeric_context(games: pd.DataFrame, comfort: np.ndarray | None = None) -> np.ndarray:
    elo = games["elo_diff_blue"].to_numpy(dtype=float)
    elo = np.nan_to_num(elo, nan=0.0)
    game_index = games["game_index"].to_numpy(dtype=float)
    score_diff = (
        games["series_score_blue_before"].to_numpy(dtype=float)
        - games["series_score_red_before"].to_numpy(dtype=float)
    )
    cols = [elo, game_index, score_diff]
    if comfort is not None and comfort.shape[1] > 0:
        for j in range(comfort.shape[1]):
            cols.append(comfort[:, j])
    return np.column_stack(cols)


def build_matrix(games: pd.DataFrame, spec: FeatureSpec, comfort: np.ndarray | None = None) -> sparse.csr_matrix:
    """Build the sparse feature matrix for a games DataFrame."""
    n = len(games)
    hero_index = {h: i for i, h in enumerate(spec.hero_ids)}
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    offset = 0
    H = len(spec.hero_ids)
    for i, row in enumerate(games.itertuples(index=False)):
        for hid in row.picks_blue:
            j = hero_index.get(int(hid))
            if j is not None:
                rows.append(i)
                cols.append(j)
                data.append(1.0)
        for hid in row.picks_red:
            j = hero_index.get(int(hid))
            if j is not None:
                rows.append(i)
                cols.append(H + j)
                data.append(1.0)
    hero_block = sparse.csr_matrix((data, (rows, cols)), shape=(n, 2 * H))

    numeric = _numeric_context(games, comfort)
    mean = np.asarray(spec.numeric_mean, dtype=float)
    std = np.asarray(spec.numeric_std, dtype=float)
    numeric = (numeric - mean) / std
    year_values = games["year"].to_numpy(dtype=int)
    year_block = (year_values[:, None] == np.asarray(spec.years)[None, :]).astype(float)

    return sparse.hstack(
        [hero_block, sparse.csr_matrix(numeric), sparse.csr_matrix(year_block)],
        format="csr",
    )


def build_one(
    spec: FeatureSpec,
    picks_blue: Iterable[int],
    picks_red: Iterable[int],
    elo_diff: float = 0.0,
    game_index: int = 1,
    score_diff: int = 0,
    year: int = 2026,
    comfort: np.ndarray | None = None,
) -> sparse.csr_matrix:
    """Build a 1-row feature matrix for simulator queries."""
    H = len(spec.hero_ids)
    hero_index = {h: i for i, h in enumerate(spec.hero_ids)}
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for hid in picks_blue:
        j = hero_index.get(int(hid))
        if j is not None:
            rows.append(0)
            cols.append(j)
            data.append(1.0)
    for hid in picks_red:
        j = hero_index.get(int(hid))
        if j is not None:
            rows.append(0)
            cols.append(H + j)
            data.append(1.0)
    hero_block = sparse.csr_matrix((data, (rows, cols)), shape=(1, 2 * H))

    numeric = np.array([[elo_diff, game_index, score_diff]], dtype=float)
    if spec.n_comfort_features > 0:
        c = np.zeros((1, spec.n_comfort_features), dtype=float) if comfort is None else \
            np.asarray(comfort, dtype=float).reshape(1, -1)
        numeric = np.hstack([numeric, c])
    numeric = (numeric - np.asarray(spec.numeric_mean)) / np.asarray(spec.numeric_std)
    year_block = np.array([[1.0 if year == y else 0.0 for y in spec.years]])
    return sparse.hstack(
        [hero_block, sparse.csr_matrix(numeric), sparse.csr_matrix(year_block)], format="csr"
    )


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class PlattCalibrator:
    """Logistic recalibration on the validation split."""

    model: LogisticRegression | None = None
    fallback: float | None = None

    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        p = np.asarray(p, dtype=float)
        y = np.asarray(y, dtype=int)
        if len(np.unique(y)) < 2:
            self.fallback = float(y.mean())
            return self
        self.model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        self.model.fit(_logit(p).reshape(-1, 1), y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.model is None:
            return np.full_like(p, self.fallback if self.fallback is not None else p.mean())
        return self.model.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass
class CalibratedModel:
    name: str
    estimator: Any
    calibrator: PlattCalibrator | None = None

    def raw_proba(self, X: sparse.csr_matrix) -> np.ndarray:
        if hasattr(self.estimator, "predict_proba"):
            return self.estimator.predict_proba(X)[:, 1]
        return self.estimator(X)

    def predict_proba(self, X: sparse.csr_matrix) -> np.ndarray:
        p = self.raw_proba(X)
        if self.calibrator is not None:
            p = self.calibrator.predict(p)
        return np.clip(p, 1e-6, 1 - 1e-6)


def fit_linear(
    X: sparse.csr_matrix,
    y: np.ndarray,
    C: float = 0.03,
    max_iter: int = 5000,
    sample_weight: np.ndarray | None = None,
) -> LogisticRegression:
    model = LogisticRegression(
        C=C,
        penalty="l2",
        solver="lbfgs",
        max_iter=max_iter,
        fit_intercept=True,
    )
    model.fit(X, y, sample_weight=sample_weight)
    return model


def fit_lgbm(
    X: sparse.csr_matrix,
    y: np.ndarray,
    X_val: sparse.csr_matrix | None = None,
    y_val: np.ndarray | None = None,
    n_estimators: int = 1200,
    learning_rate: float = 0.02,
    num_leaves: int = 15,
    min_child_samples: int = 40,
    feature_fraction: float = 0.5,
    bagging_fraction: float = 0.8,
    reg_lambda: float = 3.0,
    random_state: int = 42,
    sample_weight: np.ndarray | None = None,
    eval_sample_weight: np.ndarray | None = None,
) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        max_depth=4,
        min_child_samples=min_child_samples,
        colsample_bytree=feature_fraction,
        subsample=bagging_fraction,
        subsample_freq=1,
        reg_lambda=reg_lambda,
        random_state=random_state,
        n_jobs=4,
        verbose=-1,
    )
    callbacks = []
    eval_set = None
    eval_weights = None
    if X_val is not None and y_val is not None:
        eval_set = [(X_val, y_val)]
        callbacks = [lgb.early_stopping(100, verbose=False)]
        if eval_sample_weight is not None:
            eval_weights = [eval_sample_weight]
    model.fit(
        X, y,
        sample_weight=sample_weight,
        eval_set=eval_set,
        eval_sample_weight=eval_weights,
        callbacks=callbacks,
    )
    return model


# ---------------------------------------------------------------------------
# Ensemble / simulator artifact
# ---------------------------------------------------------------------------


@dataclass
class OutcomeEnsemble:
    """A set of calibrated models + their shared feature spec."""

    spec: FeatureSpec
    models: list[CalibratedModel]

    def predict_proba(self, X: sparse.csr_matrix) -> np.ndarray:
        preds = np.column_stack([m.predict_proba(X) for m in self.models])
        return preds.mean(axis=1)

    def predict_std(self, X: sparse.csr_matrix) -> np.ndarray:
        preds = np.column_stack([m.predict_proba(X) for m in self.models])
        return preds.std(axis=1)

    def predict_one(
        self,
        picks_blue: list[int],
        picks_red: list[int],
        elo_diff: float = 0.0,
        game_index: int = 1,
        score_diff: int = 0,
        year: int = 2026,
        comfort: np.ndarray | None = None,
    ) -> tuple[float, float]:
        X = build_one(self.spec, picks_blue, picks_red, elo_diff, game_index, score_diff, year,
                      comfort=comfort)
        return float(self.predict_proba(X)[0]), float(self.predict_std(X)[0])

    def save(self, path: Path) -> None:
        joblib.dump(
            {"spec": self.spec.to_dict(), "models": self.models},
            path,
            compress=3,
        )

    @classmethod
    def load(cls, path: Path) -> "OutcomeEnsemble":
        payload = joblib.load(path)
        return cls(spec=FeatureSpec.from_dict(payload["spec"]), models=payload["models"])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    out = {
        "n": int(len(y)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, p >= 0.5)),
        "mean_pred": float(p.mean()),
        "base_rate": float(y.mean()),
        "ece_10": expected_calibration_error(y, p, 10),
    }
    try:
        out["auc"] = float(roc_auc_score(y, p))
    except ValueError:
        out["auc"] = float("nan")
    return out


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> "pd.DataFrame":
    import pandas as pd
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin": b,
                "lo": bins[b],
                "hi": bins[b + 1],
                "n": int(mask.sum()),
                "mean_p": float(p[mask].mean()),
                "mean_y": float(y[mask].mean()),
            }
        )
    return pd.DataFrame(rows)
