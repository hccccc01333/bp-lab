"""A03: hero-embedding linear ranker ("Draft Atlas" surrogate).

A low-dimensional embedding per hero plus a linear map from the pooled draft
context produces one score per hero.  Parameters are learned with a masked
listwise softmax objective using plain numpy gradient descent.  This is a
small, faithful implementation of the *idea* (hero representation + linear
ranking), not a copy of any proprietary production model.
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
    label_index_of,
    legal_mask_of,
    listwise_softmax_loss,
    make_prediction,
    masked_probs,
)


class HeroEmbeddingLinearPolicy(NpzPolicyMixin):
    """Embedding-by-context linear scorer trained with listwise softmax.

    Status: research surrogate of the "Draft Atlas" idea (hero representation
    plus linear ranking), not a reproduction of a proprietary model.  Data
    validity policy is controlled by the benchmark, not by this method.

    Parameters
    ----------
    dim:
        Hero embedding dimension (small, CPU-friendly).
    epochs:
        Full-batch gradient-descent epochs (<= 30 by default).
    lr:
        Learning rate for the joint embedding / context-map update.
    l2:
        L2 regularisation coefficient on embeddings and the context map.
    seed:
        Seed for the deterministic parameter initialisation.
    """

    name = "A03_hero_embedding_linear"
    family = "recommendation"

    def __init__(
        self,
        dim: int = 16,
        epochs: int = 12,
        lr: float = 0.05,
        l2: float = 1e-4,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        self.dim = max(1, int(dim))
        self.epochs = max(0, min(int(epochs), 30))
        self.lr = float(lr)
        self.l2 = float(l2)
        self.seed = int(seed)

        self.hero_ids: tuple[int, ...] = ()
        self.embedding: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.context_map: np.ndarray = np.zeros((self.dim, 0), dtype=np.float64)
        self.hero_bias: np.ndarray = np.zeros(0, dtype=np.float64)
        self._fitted = False

    # -- interface ----------------------------------------------------------
    def fit(
        self,
        train_tasks: Sequence[Any],
        val_tasks: Sequence[Any] | None = None,
    ) -> "HeroEmbeddingLinearPolicy":
        """Fit embeddings and the context map on train tasks only."""
        del val_tasks
        tasks = list(train_tasks)
        if not tasks:
            raise ValueError("HeroEmbeddingLinearPolicy.fit needs at least one train task")

        self.hero_ids = tuple(int(h) for h in tasks[0].state.hero_table.hero_ids)
        n_heroes = len(self.hero_ids)
        contexts = np.stack([draft_context(task) for task in tasks])
        context_dim = contexts.shape[1]
        masks = [legal_mask_of(task) for task in tasks]
        labels = [label_index_of(task) for task in tasks]

        rng = np.random.default_rng(self.seed)
        scale = 0.1 / max(1.0, np.sqrt(self.dim))
        embedding = rng.normal(0.0, scale, size=(n_heroes, self.dim))
        context_map = rng.normal(0.0, scale, size=(self.dim, context_dim))
        hero_bias = np.zeros(n_heroes, dtype=np.float64)
        n_tasks = len(tasks)

        for _ in range(self.epochs):
            grad_emb = np.zeros_like(embedding)
            grad_map = np.zeros_like(context_map)
            grad_bias = np.zeros_like(hero_bias)
            for context, mask, label in zip(contexts, masks, labels):
                latent = context_map @ context
                scores = embedding @ latent + hero_bias
                _, grad = listwise_softmax_loss(scores, mask, label)
                grad_emb += np.outer(grad, latent)
                grad_map += np.outer(embedding.T @ grad, context)
                grad_bias += grad
            embedding -= self.lr * (grad_emb / n_tasks + self.l2 * embedding)
            context_map -= self.lr * (grad_map / n_tasks + self.l2 * context_map)
            hero_bias -= self.lr * (grad_bias / n_tasks)

        self.embedding = embedding
        self.context_map = context_map
        self.hero_bias = hero_bias
        self._fitted = True
        return self

    def predict(self, task: Any) -> Prediction:
        """Return the full legal-pool distribution for one decision."""
        if not self._fitted:
            raise RuntimeError("HeroEmbeddingLinearPolicy.predict called before fit")
        t0 = time.perf_counter()
        target_ids = tuple(int(h) for h in task.state.hero_table.hero_ids)
        embedding = align_hero_rows(self.embedding, self.hero_ids, target_ids)
        bias = align_hero_rows(self.hero_bias, self.hero_ids, target_ids)
        latent = self.context_map @ draft_context(task)
        scores = embedding @ latent + bias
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
            "context_map": self.context_map,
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
        self.context_map = np.asarray(state["context_map"], dtype=np.float64)
        self.hero_bias = np.asarray(state["hero_bias"], dtype=np.float64)
        self._fitted = True
