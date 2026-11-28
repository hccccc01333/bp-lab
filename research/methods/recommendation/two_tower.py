"""A04: two-tower hero/state dot-product ranker.

One tower maps the pooled BP state into a ``d``-dimensional vector; the other
maps each hero's identity embedding and static features (role, meta rates)
into the same space.  Scores are dot products masked to the legal action set
and trained with a listwise softmax objective.  Both towers stay small
(``d <= 32``) and deterministic given the seed.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from research.core.interfaces import Prediction
from research.methods.base import (
    NpzPolicyMixin,
    align_hero_rows,
    draft_context,
    hero_static_features,
    label_index_of,
    legal_mask_of,
    listwise_softmax_loss,
    make_prediction,
    masked_probs,
)


class TwoTowerPolicy(NpzPolicyMixin):
    """Two-tower dot-product coach-action predictor.

    Status: research surrogate of a two-tower retriever, not a reproduction
    of a proprietary production model.  Data-validity policy is controlled by
    the benchmark, not by this method.

    Parameters
    ----------
    dim:
        Shared tower width (capped at 32).
    epochs:
        Full-batch gradient-descent epochs (capped at 30).
    lr:
        Learning rate for the joint tower update.
    l2:
        L2 regularisation coefficient on all learned matrices.
    seed:
        Seed for deterministic initialisation.
    """

    name = "A04_two_tower"
    family = "recommendation"

    def __init__(
        self,
        dim: int = 32,
        epochs: int = 12,
        lr: float = 0.05,
        l2: float = 1e-4,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        self.dim = max(1, min(int(dim), 32))
        self.epochs = max(0, min(int(epochs), 30))
        self.lr = float(lr)
        self.l2 = float(l2)
        self.seed = int(seed)

        self.hero_ids: tuple[int, ...] = ()
        self.embedding: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.hero_projection: np.ndarray = np.zeros((self.dim, 0), dtype=np.float64)
        self.state_projection: np.ndarray = np.zeros((self.dim, 0), dtype=np.float64)
        self.hero_bias: np.ndarray = np.zeros(0, dtype=np.float64)
        self._fitted = False

    # -- interface ----------------------------------------------------------
    def fit(
        self,
        train_tasks: Sequence[Any],
        val_tasks: Sequence[Any] | None = None,
    ) -> "TwoTowerPolicy":
        """Fit both towers on train tasks only with masked listwise softmax."""
        del val_tasks
        tasks = list(train_tasks)
        if not tasks:
            raise ValueError("TwoTowerPolicy.fit needs at least one train task")

        self.hero_ids = tuple(int(h) for h in tasks[0].state.hero_table.hero_ids)
        n_heroes = len(self.hero_ids)
        static = hero_static_features(tasks[0])
        static_dim = static.shape[1]
        contexts = np.stack([draft_context(task) for task in tasks])
        context_dim = contexts.shape[1]
        masks = [legal_mask_of(task) for task in tasks]
        labels = [label_index_of(task) for task in tasks]

        rng = np.random.default_rng(self.seed)
        scale = 0.1 / max(1.0, np.sqrt(self.dim))
        embedding = rng.normal(0.0, scale, size=(n_heroes, self.dim))
        hero_projection = rng.normal(0.0, scale, size=(self.dim, static_dim))
        state_projection = rng.normal(0.0, scale, size=(self.dim, context_dim))
        hero_bias = np.zeros(n_heroes, dtype=np.float64)
        n_tasks = len(tasks)
        inv_sqrt_d = 1.0 / np.sqrt(self.dim)

        for _ in range(self.epochs):
            hero_vectors = embedding + static @ hero_projection.T
            grad_emb = np.zeros_like(embedding)
            grad_hero_proj = np.zeros_like(hero_projection)
            grad_state_proj = np.zeros_like(state_projection)
            grad_bias = np.zeros_like(hero_bias)
            for context, mask, label in zip(contexts, masks, labels):
                state_vector = state_projection @ context
                scores = inv_sqrt_d * (hero_vectors @ state_vector) + hero_bias
                _, grad = listwise_softmax_loss(scores, mask, label)
                grad_state_vector = inv_sqrt_d * (hero_vectors.T @ grad)
                grad_state_proj += np.outer(grad_state_vector, context)
                grad_hero_vectors = inv_sqrt_d * np.outer(grad, state_vector)  # (H, d)
                grad_emb += grad_hero_vectors
                grad_hero_proj += grad_hero_vectors.T @ static
                grad_bias += grad

            embedding -= self.lr * (grad_emb / n_tasks + self.l2 * embedding)
            hero_projection -= self.lr * (grad_hero_proj / n_tasks + self.l2 * hero_projection)
            state_projection -= self.lr * (grad_state_proj / n_tasks + self.l2 * state_projection)
            hero_bias -= self.lr * (grad_bias / n_tasks)

        self.embedding = embedding
        self.hero_projection = hero_projection
        self.state_projection = state_projection
        self.hero_bias = hero_bias
        self._fitted = True
        return self

    def predict(self, task: Any) -> Prediction:
        """Return the full legal-pool distribution for one decision."""
        if not self._fitted:
            raise RuntimeError("TwoTowerPolicy.predict called before fit")
        t0 = time.perf_counter()
        target_ids = tuple(int(h) for h in task.state.hero_table.hero_ids)
        embedding = align_hero_rows(self.embedding, self.hero_ids, target_ids)
        bias = align_hero_rows(self.hero_bias, self.hero_ids, target_ids)
        hero_vectors = embedding + hero_static_features(task) @ self.hero_projection.T
        state_vector = self.state_projection @ draft_context(task)
        scores = (hero_vectors @ state_vector) / np.sqrt(self.dim) + bias
        legal_probs = masked_probs(scores, legal_mask_of(task))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return make_prediction(task, legal_probs, latency_ms)

    # -- persistence --------------------------------------------------------
    def _state_dict(self) -> dict[str, np.ndarray]:
        return {
            "dim": np.array(self.dim),
            "epochs": np.array(self.epochs),
            "lr": np.array(self.lr),
            "l2": np.array(self.l2),
            "seed": np.array(self.seed),
            "hero_ids": np.asarray(self.hero_ids, dtype=np.int64),
            "embedding": self.embedding,
            "hero_projection": self.hero_projection,
            "state_projection": self.state_projection,
            "hero_bias": self.hero_bias,
        }

    def _restore_state(self, state: dict[str, np.ndarray]) -> None:
        self.dim = int(state["dim"])
        self.epochs = int(state["epochs"])
        self.lr = float(state["lr"])
        self.l2 = float(state["l2"])
        self.seed = int(state["seed"])
        self.hero_ids = tuple(int(h) for h in state["hero_ids"])
        self.embedding = np.asarray(state["embedding"], dtype=np.float64)
        self.hero_projection = np.asarray(state["hero_projection"], dtype=np.float64)
        self.state_projection = np.asarray(state["state_projection"], dtype=np.float64)
        self.hero_bias = np.asarray(state["hero_bias"], dtype=np.float64)
        self._fitted = True
