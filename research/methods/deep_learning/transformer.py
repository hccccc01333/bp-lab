"""A05: small causal sequence transformer over the action prefix.

The model embeds the chronological prefix of already-decided heroes, appends
a query token derived from the pooled draft context, and reads the next-action
distribution from the final causal position.  Illegal actions are masked
before softmax.  It is deliberately tiny (d_model <= 32, <= 2 layers, <= 2
heads, <= 12 epochs) and pads short prefixes, so it degrades gracefully when a
sequence is shorter than the window.  It is a research surrogate, not a
reproduction of any production-scale transformer.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.core.interfaces import Prediction
from research.methods.base import (
    action_prefix,
    draft_context,
    label_index_of,
    legal_mask_of,
    make_prediction,
    masked_probs,
)


class _TinyTransformer(nn.Module):
    """Minimal causal transformer backbone for next-action prediction."""

    def __init__(
        self,
        n_heroes: int,
        context_dim: int,
        d_model: int,
        nhead: int,
        n_layers: int,
        max_len: int,
    ) -> None:
        super().__init__()
        self.n_heroes = int(n_heroes)
        self.max_len = int(max_len)
        self.nhead = int(nhead)
        self.pad_index = int(n_heroes)
        self.scale = float(np.sqrt(d_model))
        self.hero_embedding = nn.Embedding(n_heroes + 1, d_model, padding_idx=n_heroes)
        self.position_embedding = nn.Embedding(max_len + 1, d_model)
        self.context_projection = nn.Linear(context_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.output_bias = nn.Parameter(torch.zeros(n_heroes))

    def forward(
        self,
        prefix: torch.Tensor,
        context: torch.Tensor,
        query_position: torch.Tensor,
    ) -> torch.Tensor:
        """Return logits of shape ``(B, H)`` for the next action."""
        batch, window = prefix.shape
        positions = torch.arange(window, device=prefix.device).unsqueeze(0).expand(batch, -1)
        prefix_vectors = self.hero_embedding(prefix) + self.position_embedding(positions)
        query_vector = self.context_projection(context) + self.position_embedding(query_position)
        src = torch.cat([prefix_vectors, query_vector.unsqueeze(1)], dim=1)
        length = window + 1
        future = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
        key_pad = torch.zeros(batch, length, dtype=torch.bool)
        key_pad[:, :window] = prefix.eq(self.pad_index)
        attention_mask = future.unsqueeze(0) | key_pad.unsqueeze(1)  # (B, L, L)
        # A fully masked query row is backend-dependent (some torch versions
        # propagate NaNs from every padding row).  Padding queries may attend
        # themselves; real queries still cannot attend padding keys.
        padding_query = torch.zeros(batch, length, dtype=torch.bool, device=prefix.device)
        padding_query[:, :window] = prefix.eq(self.pad_index)
        eye = torch.eye(length, dtype=torch.bool, device=prefix.device).unsqueeze(0)
        attention_mask = attention_mask & ~(padding_query.unsqueeze(2) & eye)
        attention_mask = attention_mask.repeat_interleave(self.nhead, dim=0)
        hidden = self.encoder(src, mask=attention_mask)
        query_hidden = hidden[:, -1, :]
        weights = self.hero_embedding.weight[: self.n_heroes]
        return (query_hidden @ weights.T) / self.scale + self.output_bias


class TransformerPolicy:
    """Causal prefix transformer with a legal-masked next-action head.

    Status: research surrogate -- a deliberately tiny transformer, not a
    reproduction of any production-scale model.  Data-validity policy is
    controlled by the benchmark, not by this method.

    Parameters
    ----------
    d_model:
        Transformer / embedding width (capped at 32).
    n_layers:
        Number of encoder layers (capped at 2).
    nhead:
        Number of attention heads (capped at 2).
    max_len:
        Prefix window length; shorter prefixes are right-padded.
    epochs:
        Training epochs (capped at 12).
    lr:
        Adam learning rate.
    batch_size:
        Mini-batch size.  The historical default is a fixed, unshuffled order.
    seed:
        Seed for torch initialisation and deterministic CPU training.
    feature_mode:
        ``full`` uses the chronological prefix and pooled context (the original
        A05 behaviour); ``context_only`` suppresses the explicit ordered prefix
        and prefix-length signal but retains pooled state features, some of
        which (step/pick counts and role aggregates) are themselves derived from
        draft state; ``prefix_only`` zeros the pooled context vector.
    shuffle_train:
        Shuffle mini-batches once per epoch with the seeded torch RNG.  Default
        ``False`` preserves the original fixed-order training exactly.
    early_stopping:
        Select the epoch with minimum validation NLL and restore its weights.
        Default ``False`` ignores ``val_tasks`` for backward compatibility.
    patience:
        Stop after this many validation epochs without a sufficient NLL improvement.
    min_delta:
        Minimum validation-NLL decrease counted as an improvement.
    epoch_callback:
        Optional ``(epoch, val_nll, cpu_state_dict)`` hook.  Supplying it enables
        per-epoch validation even when ``early_stopping=False``; the A05 matrix
        uses this to score fixed checkpoints from one shared training trajectory.
        It never changes optimisation or checkpoint selection.  The state dict
        contains torch tensors and is intentionally not JSON-serialisable.
    """

    name = "A05_transformer"
    family = "deep_learning"

    def __init__(
        self,
        d_model: int = 32,
        n_layers: int = 1,
        nhead: int = 2,
        max_len: int = 12,
        epochs: int = 8,
        lr: float = 1e-3,
        batch_size: int = 32,
        seed: int = 42,
        feature_mode: str = "full",
        shuffle_train: bool = False,
        early_stopping: bool = False,
        patience: int = 2,
        min_delta: float = 0.0,
        epoch_callback: Callable[
            [int, float, dict[str, torch.Tensor]], None
        ] | None = None,
        **kwargs: Any,
    ) -> None:
        self.d_model = max(2, min(int(d_model), 32))
        self.n_layers = max(1, min(int(n_layers), 2))
        self.nhead = max(1, min(int(nhead), 2))
        self.max_len = max(1, int(max_len))
        self.epochs = max(0, min(int(epochs), 12))
        self.lr = float(lr)
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.feature_mode = self._validate_feature_mode(feature_mode)
        self.shuffle_train = bool(shuffle_train)
        self.early_stopping = bool(early_stopping)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        if self.patience < 1:
            raise ValueError("patience must be at least 1")
        if not np.isfinite(self.min_delta) or self.min_delta < 0.0:
            raise ValueError("min_delta must be finite and non-negative")
        if self.early_stopping and self.epochs < 1:
            raise ValueError("early_stopping requires epochs >= 1")
        self.epoch_callback = epoch_callback

        self.hero_ids: tuple[int, ...] = ()
        self.context_dim = 0
        self.model: _TinyTransformer | None = None
        self.meta: dict[str, Any] = {"backend": "torch"}

    @staticmethod
    def _validate_feature_mode(mode: str) -> str:
        value = str(mode)
        if value not in ("full", "context_only", "prefix_only"):
            raise ValueError(
                f"unknown feature_mode={mode!r}; expected 'full', 'context_only', or 'prefix_only'"
            )
        return value

    # -- data preparation ---------------------------------------------------
    def _tensors(self, tasks: Sequence[Any], pad_index: int) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        prefixes: list[list[int]] = []
        contexts: list[np.ndarray] = []
        labels: list[int] = []
        masks: list[np.ndarray] = []
        query_positions: list[int] = []
        for task in tasks:
            prefix = action_prefix(task, max_len=self.max_len)
            query_position = min(len(prefix), self.max_len)
            if self.feature_mode == "context_only":
                # Remove both prefix identities and the length signal carried by
                # the query position.  Every prefix key is padding/masked.
                prefix = []
                query_position = 0
            prefixes.append(prefix + [pad_index] * (self.max_len - len(prefix)))
            context = draft_context(task)
            if self.feature_mode == "prefix_only":
                context = np.zeros_like(context)
            contexts.append(context)
            labels.append(label_index_of(task))
            masks.append(legal_mask_of(task))
            query_positions.append(query_position)
        return (
            torch.tensor(prefixes, dtype=torch.long),
            torch.tensor(np.stack(contexts), dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(np.stack(masks), dtype=torch.bool),
            torch.tensor(query_positions, dtype=torch.long),
        )

    @staticmethod
    def _mean_nll(
        model: _TinyTransformer,
        tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        batch_size: int,
    ) -> float:
        """Validation NLL over legal actions, without touching model weights."""
        prefixes, contexts, labels, masks, query_positions = tensors
        model.eval()
        total = 0.0
        n_tasks = int(labels.numel())
        with torch.no_grad():
            for start in range(0, n_tasks, batch_size):
                stop = min(start + batch_size, n_tasks)
                logits = model(
                    prefixes[start:stop], contexts[start:stop], query_positions[start:stop]
                )
                masked = logits.masked_fill(~masks[start:stop], -1e9)
                loss = F.cross_entropy(masked, labels[start:stop])
                total += float(loss.item()) * (stop - start)
        return total / max(1, n_tasks)

    # -- interface ----------------------------------------------------------
    def fit(
        self,
        train_tasks: Sequence[Any],
        val_tasks: Sequence[Any] | None = None,
    ) -> "TransformerPolicy":
        """Train on train tasks, optionally selecting a checkpoint on validation NLL.

        With the default ``early_stopping=False`` and no callback, validation
        tasks are ignored exactly as in the original implementation.
        """
        tasks = list(train_tasks)
        if not tasks:
            raise ValueError("TransformerPolicy.fit needs at least one train task")
        validation_tasks = list(val_tasks) if val_tasks is not None else []
        monitor_validation = self.early_stopping or self.epoch_callback is not None
        if monitor_validation and not validation_tasks:
            raise ValueError("validation monitoring needs at least one val task")

        self.hero_ids = tuple(int(h) for h in tasks[0].state.hero_table.hero_ids)
        n_heroes = len(self.hero_ids)
        context_dim = draft_context(tasks[0]).shape[0]
        self.context_dim = int(context_dim)

        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        model = _TinyTransformer(
            n_heroes=n_heroes,
            context_dim=context_dim,
            d_model=self.d_model,
            nhead=self.nhead,
            n_layers=self.n_layers,
            max_len=self.max_len,
        )
        train_tensors = self._tensors(tasks, model.pad_index)
        val_tensors = (
            self._tensors(validation_tasks, model.pad_index) if monitor_validation else None
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        prefixes, contexts, labels, masks, query_positions = train_tensors
        n_tasks = len(tasks)
        history: list[dict[str, Any]] = []
        best_epoch: int | None = None
        best_val_nll: float | None = None
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0

        for epoch in range(1, self.epochs + 1):
            model.train()
            order = torch.randperm(n_tasks) if self.shuffle_train else None
            for start in range(0, n_tasks, self.batch_size):
                stop = min(start + self.batch_size, n_tasks)
                selection: torch.Tensor | slice
                selection = order[start:stop] if order is not None else slice(start, stop)
                logits = model(
                    prefixes[selection], contexts[selection], query_positions[selection]
                )
                legal = masks[selection]
                masked = logits.masked_fill(~legal, -1e9)
                loss = F.cross_entropy(masked, labels[selection])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if monitor_validation and val_tensors is not None:
                val_nll = self._mean_nll(model, val_tensors, self.batch_size)
                history.append({"epoch": epoch, "val_nll": float(val_nll)})
                if self.epoch_callback is not None:
                    state = {
                        name: value.detach().cpu().clone()
                        for name, value in model.state_dict().items()
                    }
                    self.epoch_callback(epoch, float(val_nll), state)
                if self.early_stopping:
                    improved = (
                        best_val_nll is None
                        or val_nll < best_val_nll - self.min_delta
                    )
                    if improved:
                        best_epoch = epoch
                        best_val_nll = float(val_nll)
                        best_state = {
                            name: value.detach().cpu().clone()
                            for name, value in model.state_dict().items()
                        }
                        stale_epochs = 0
                    else:
                        stale_epochs += 1
                        if stale_epochs >= self.patience:
                            break

        if self.early_stopping:
            if best_state is None:  # defensive: epochs >= 1 was checked in __init__
                raise RuntimeError("early stopping did not produce a checkpoint")
            model.load_state_dict(best_state)
        model.eval()
        self.model = model
        self.meta = {
            "backend": "torch",
            "feature_mode": self.feature_mode,
            "shuffle_train": self.shuffle_train,
            "early_stopping": self.early_stopping,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "epochs_configured": self.epochs,
            "epochs_completed": len(history) if monitor_validation else self.epochs,
            "best_epoch": best_epoch,
            "best_val_nll": best_val_nll,
            "validation_history": history,
        }
        return self

    def predict(self, task: Any) -> Prediction:
        """Return the full legal-pool distribution for one decision."""
        if self.model is None:
            raise RuntimeError("TransformerPolicy.predict called before fit")
        t0 = time.perf_counter()
        target_ids = tuple(int(h) for h in task.state.hero_table.hero_ids)
        prefix = action_prefix(task, max_len=self.max_len)
        query_position = min(len(prefix), self.max_len)
        if self.feature_mode == "context_only":
            prefix = []
            query_position = 0
        prefix_ids = prefix + [self.model.pad_index] * (self.max_len - len(prefix))
        prefix_tensor = torch.tensor([prefix_ids], dtype=torch.long)
        context = draft_context(task)
        if self.feature_mode == "prefix_only":
            context = np.zeros_like(context)
        context_tensor = torch.tensor(context[None, :], dtype=torch.float32)
        query_position_tensor = torch.tensor([query_position], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(prefix_tensor, context_tensor, query_position_tensor)[0].numpy()
        pos = {int(h): i for i, h in enumerate(self.hero_ids)}
        scores = np.full(len(target_ids), -np.inf, dtype=np.float64)
        for j, hero in enumerate(target_ids):
            index = pos.get(int(hero))
            if index is not None:
                scores[j] = float(logits[index])
        legal_probs = masked_probs(scores, legal_mask_of(task))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        meta = {"backend": "torch"}
        if self.feature_mode != "full":
            meta["feature_mode"] = self.feature_mode
        return make_prediction(
            task,
            legal_probs,
            latency_ms,
            meta=meta,
        )

    # -- persistence --------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        """Persist the torch state dict and configuration."""
        if self.model is None:
            raise RuntimeError("TransformerPolicy.save called before fit")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.model.state_dict(),
            "hero_ids": np.asarray(self.hero_ids, dtype=np.int64),
            "config": {
                "d_model": self.d_model,
                "n_layers": self.n_layers,
                "nhead": self.nhead,
                "max_len": self.max_len,
                "epochs": self.epochs,
                "lr": self.lr,
                "batch_size": self.batch_size,
                "seed": self.seed,
                "feature_mode": self.feature_mode,
                "shuffle_train": self.shuffle_train,
                "early_stopping": self.early_stopping,
                "patience": self.patience,
                "min_delta": self.min_delta,
                "context_dim": self.context_dim,
            },
        }
        torch.save(payload, target)
        return target

    def load(self, path: str | Path) -> "TransformerPolicy":
        """Restore a fitted transformer from disk."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(target)
        payload = torch.load(target, map_location="cpu", weights_only=False)
        config = payload["config"]
        self.d_model = int(config["d_model"])
        self.n_layers = int(config["n_layers"])
        self.nhead = int(config["nhead"])
        self.max_len = int(config["max_len"])
        self.epochs = int(config["epochs"])
        self.lr = float(config["lr"])
        self.batch_size = int(config["batch_size"])
        self.seed = int(config["seed"])
        self.feature_mode = self._validate_feature_mode(config.get("feature_mode", "full"))
        self.shuffle_train = bool(config.get("shuffle_train", False))
        self.early_stopping = bool(config.get("early_stopping", False))
        self.patience = int(config.get("patience", 2))
        self.min_delta = float(config.get("min_delta", 0.0))
        if self.patience < 1:
            raise ValueError("saved patience must be at least 1")
        if not np.isfinite(self.min_delta) or self.min_delta < 0.0:
            raise ValueError("saved min_delta must be finite and non-negative")
        self.context_dim = int(config["context_dim"])
        self.hero_ids = tuple(int(h) for h in payload["hero_ids"])
        model = _TinyTransformer(
            n_heroes=len(self.hero_ids),
            context_dim=self.context_dim,
            d_model=self.d_model,
            nhead=self.nhead,
            n_layers=self.n_layers,
            max_len=self.max_len,
        )
        model.load_state_dict(payload["state_dict"])
        model.eval()
        self.model = model
        self.meta = {
            "backend": "torch",
            "feature_mode": self.feature_mode,
            "shuffle_train": self.shuffle_train,
            "early_stopping": self.early_stopping,
            "patience": self.patience,
            "min_delta": self.min_delta,
        }
        return self
