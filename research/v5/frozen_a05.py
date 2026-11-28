"""Frozen A05 logits interface for V5 F1 residual fusion.

Why this exists
---------------
V5 F1 fuses ``z_final(h) = z_A05(h) + lambda * g_theta(s,h)``.  It needs the
RAW A05 logits (before legal-mask softmax), from a FROZEN checkpoint, for an
arbitrary BP task.  The research lab's ``TransformerPolicy.predict`` returns
legal-masked probabilities, not raw logits, so F1 cannot consume it directly.

This module loads a saved A05 checkpoint (``TransformerPolicy.load``) and
exposes ``raw_logits(task)`` -> full-array logits indexed by the task's hero
space.  The model is never trained here; weights are frozen at load time.

Checkpoint source (verified 2026-11-25)
----------------------------------------
``reports/a05_ablation/models/full__fixed__early_stop/seed_42.pt`` etc.
Config: d_model=32, n_layers=1, nhead=2, max_len=12, context_dim=40,
feature_mode='full', 133 heroes.  V4 confirmed A05 is the cross-origin
leader (Top-3 ~0.41), so this is the correct frozen backbone.

Honest scope
------------
- The ablation checkpoint uses the A05 FULL feature mode but its training set
  may differ from the V4 FINAL run; for strict E00 comparability, register the
  exact checkpoint origin per experiment.
- Raw logits here are unmasked: callers must apply the legal mask themselves
  before softmax (see ``masked_probs`` / ``legal_mask_of`` in methods.base).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from research.core.interfaces import Prediction
from research.methods.deep_learning.transformer import TransformerPolicy, _TinyTransformer
from research.methods.base import action_prefix, draft_context, legal_mask_of


DEFAULT_CKPT = Path(
    "reports/a05_ablation/models/full__fixed__early_stop/seed_42.pt"
)


class FrozenA05:
    """Load an A05 checkpoint once; serve raw logits with frozen weights."""

    def __init__(self, checkpoint: str | Path = DEFAULT_CKPT, seed: str = "42") -> None:
        ckpt = Path(checkpoint)
        if ckpt.is_dir():
            ckpt = ckpt / f"seed_{seed}.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"A05 checkpoint not found: {ckpt}")

        # Reuse the policy's own loader so config / hero_ids / weights match exactly.
        policy = TransformerPolicy()
        policy.load(ckpt)
        if policy.model is None:
            raise RuntimeError("loaded A05 policy has no model")
        self.policy = policy
        self.model: _TinyTransformer = policy.model
        self.model.eval()  # inference mode: dropout off (already 0.0 in config)
        for p in self.model.parameters():
            p.requires_grad_(False)  # hard-freeze weights for V5 F1
        self.hero_ids: tuple[int, ...] = policy.hero_ids
        self.pos = {int(h): i for i, h in enumerate(self.hero_ids)}
        self.checkpoint = str(ckpt)
        self.config = dict(policy.meta)

    def raw_logits(self, task: Any) -> np.ndarray:
        """Return raw logits over the FULL hero space, indexed by hero_ids.

        No legal masking and no softmax — F1 residual fusion adds g_theta to
        these.  Callers apply legal_mask_of(task) before softmax.
        """
        pad = self.model.pad_index
        prefix = action_prefix(task, max_len=self.model.max_len)
        query_position = min(len(prefix), self.model.max_len)
        if self.policy.feature_mode == "context_only":
            prefix = []
            query_position = 0
        prefix_ids = prefix + [pad] * (self.model.max_len - len(prefix))
        prefix_tensor = torch.tensor([prefix_ids], dtype=torch.long)
        context = draft_context(task)
        if self.policy.feature_mode == "prefix_only":
            context = np.zeros_like(context)
        context_tensor = torch.tensor(context[None, :], dtype=torch.float32)
        qpos_tensor = torch.tensor([query_position], dtype=torch.long)

        with torch.no_grad():
            logits = self.model(prefix_tensor, context_tensor, qpos_tensor)[0].numpy()
        return np.asarray(logits, dtype=np.float64)

    def logits_by_id(self, task: Any) -> dict[int, float]:
        """Convenience: hero_id -> raw logit (only heroes in the task space)."""
        full = self.raw_logits(task)
        ids = getattr(task.state.hero_table, "hero_ids", self.hero_ids)
        return {int(h): float(full[self.pos[int(h)]]) for h in ids if int(h) in self.pos}

    def legal_probs(self, task: Any) -> np.ndarray:
        """Masked, softmaxed probability vector (E00 baseline behaviour)."""
        full = self.raw_logits(task)
        mask = legal_mask_of(task)
        masked = np.where(mask, full, -np.inf)
        peak = masked[mask].max()
        exp = np.exp(masked - peak)
        exp[~mask] = 0.0
        return exp / exp.sum()

    def describe(self) -> dict[str, Any]:
        return {
            "checkpoint": self.checkpoint,
            "n_heroes": len(self.hero_ids),
            "config": self.config,
            "frozen": True,
        }


if __name__ == "__main__":
    a05 = FrozenA05()
    print(a05.describe())
