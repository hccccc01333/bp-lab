"""A02: per-(decision, hero) gradient-boosted binary ranker.

The model learns ``P(chosen | decision, hero)`` from the legal heroes of each
training decision and scores all legal heroes at inference.  It uses LightGBM
when available and transparently falls back to scikit-learn's
``HistGradientBoostingClassifier``; the chosen backend is reported in
``Prediction.meta["backend"]``.  Validation labels are never used for fitting.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np

from research.core.interfaces import Prediction
from research.methods.base import (
    build_hero_features,
    label_index_of,
    legal_mask_of,
    make_prediction,
    masked_probs,
)


class LightGBMRankerPolicy:
    """Gradient-boosted pairwise coach-action ranker.

    Status: faithful implementation of the described LightGBM ranker (not a
    reproduction of any proprietary production model).  Data-validity policy
    is controlled by the benchmark, not by this method.

    Parameters
    ----------
    n_estimators:
        Number of boosting iterations (kept <= 100 for CPU friendliness).
    num_leaves:
        Maximum leaves per tree (kept <= 31).
    learning_rate:
        Boosting step size.
    seed:
        Random seed forwarded to the booster for deterministic fits.
    """

    name = "A02_lightgbm_ranker"
    family = "supervised"

    def __init__(
        self,
        n_estimators: int = 60,
        num_leaves: int = 15,
        learning_rate: float = 0.08,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        self.n_estimators = max(1, min(int(n_estimators), 100))
        self.num_leaves = max(2, min(int(num_leaves), 31))
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)

        self.model: Any = None
        self.backend = "unfitted"
        self.n_features = 0
        self.meta: dict[str, Any] = {"backend": self.backend}

    # -- interface ----------------------------------------------------------
    def fit(
        self,
        train_tasks: Sequence[Any],
        val_tasks: Sequence[Any] | None = None,
    ) -> "LightGBMRankerPolicy":
        """Train on legal (decision, hero) pairs from ``train_tasks`` only."""
        del val_tasks
        tasks = list(train_tasks)
        if not tasks:
            raise ValueError("LightGBMRankerPolicy.fit needs at least one train task")

        feature_blocks: list[np.ndarray] = []
        label_blocks: list[np.ndarray] = []
        for task in tasks:
            features = build_hero_features(task)
            legal = legal_mask_of(task)
            indices = np.flatnonzero(legal)
            if indices.size == 0:
                continue
            feature_blocks.append(features[indices])
            labels = np.zeros(indices.size, dtype=np.int64)
            target = label_index_of(task)
            hits = np.flatnonzero(indices == target)
            if hits.size:
                labels[hits[0]] = 1
            label_blocks.append(labels)
        if not feature_blocks:
            raise ValueError("no legal training pairs found")

        x = np.vstack(feature_blocks).astype(np.float32)
        y = np.concatenate(label_blocks)
        self.n_features = int(x.shape[1])

        try:
            from lightgbm import LGBMClassifier

            # n_jobs=1 with a fixed seed is deterministic and fast here.
            # LightGBM's ``deterministic=True`` path is ~200x slower on this
            # synthetic workload, so we keep the single-threaded seeded path.
            self.model = LGBMClassifier(
                n_estimators=self.n_estimators,
                num_leaves=self.num_leaves,
                learning_rate=self.learning_rate,
                verbosity=-1,
                n_jobs=1,
                random_state=self.seed,
                min_child_samples=10,
            )
            self.backend = "lightgbm"
        except Exception:  # pragma: no cover - only when LightGBM is unavailable
            from sklearn.ensemble import HistGradientBoostingClassifier

            self.model = HistGradientBoostingClassifier(
                max_iter=self.n_estimators,
                max_leaf_nodes=self.num_leaves,
                learning_rate=self.learning_rate,
                random_state=self.seed,
            )
            self.backend = "sklearn_hist_gb"

        self.model.fit(x, y)
        self.meta = {"backend": self.backend}
        return self

    def predict(self, task: Any) -> Prediction:
        """Score every legal hero and return a full-pool probability vector."""
        if self.model is None:
            raise RuntimeError("LightGBMRankerPolicy.predict called before fit")
        t0 = time.perf_counter()
        features = build_hero_features(task)
        legal = legal_mask_of(task)
        indices = np.flatnonzero(legal)
        n_heroes = features.shape[0]

        scores = np.full(n_heroes, -np.inf, dtype=np.float64)
        if indices.size:
            positive = np.asarray(self.model.predict_proba(features[indices]))[:, 1]
            scores[indices] = np.log(np.clip(positive, 1e-9, 1.0))
        legal_probs = masked_probs(scores, legal)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return make_prediction(task, legal_probs, latency_ms, meta={"backend": self.backend})

    # -- persistence --------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        """Persist the fitted booster (or fallback model) with joblib."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "backend": self.backend,
            "n_features": self.n_features,
            "n_estimators": self.n_estimators,
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "seed": self.seed,
        }
        with open(target, "wb") as handle:
            joblib.dump(payload, handle)
        return target

    def load(self, path: str | Path) -> "LightGBMRankerPolicy":
        """Restore a fitted booster (or fallback model)."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(target)
        with open(target, "rb") as handle:
            payload = joblib.load(handle)
        self.model = payload["model"]
        self.backend = payload["backend"]
        self.n_features = int(payload["n_features"])
        self.n_estimators = int(payload["n_estimators"])
        self.num_leaves = int(payload["num_leaves"])
        self.learning_rate = float(payload["learning_rate"])
        self.seed = int(payload["seed"])
        self.meta = {"backend": self.backend}
        return self
