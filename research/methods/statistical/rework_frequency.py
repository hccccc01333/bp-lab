"""Carrier algorithm for the rework-variant comparison: weighted / masked A01.

The only difference between the eight benchmark arms is the *training corpus*
(and, for hero/soft variants, the per-decision adjustment derived from it).  To
make that true we use one deterministic carrier: the A01 conditional-frequency
+ Markov estimator, with two explicit extra fit channels:

* ``hero_masks[i]`` -- heroes masked by LEGACY=0 in the variant sidecar.  A
  decision whose expert hero is masked supplies no positive count; a masked
  previous own action supplies no Markov transition (it is LEGACY/unknown).
* ``sample_weights[i]`` -- per-decision weight from the soft sidecar; it scales
  that decision's counts instead of being silently dropped.

Defaults reproduce A01 exactly (all weights 1, all masks None), so archived
A01-A06 numbers are untouched.  Prediction always uses the task's authoritative
full legal pool and is identical to A01's predict.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from research.methods.base import label_index_of
from research.methods.statistical.frequency import FrequencyPolicy


class ReworkFrequencyPolicy(FrequencyPolicy):
    """A01 Frequency with explicit per-decision masks / sample weights."""

    name = "A01_frequency_rework_adjusted"
    family = "statistical"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.pop("hero_masks", None)
        kwargs.pop("sample_weights", None)
        super().__init__(*args, **kwargs)
        self.adjustment_audit: dict[str, Any] = {}

    def fit(
        self,
        train_tasks: Sequence[Any],
        val_tasks: Sequence[Any] | None = None,
        *,
        hero_masks: np.ndarray | None = None,
        sample_weights: np.ndarray | None = None,
    ) -> "ReworkFrequencyPolicy":
        """Weighted, mask-aware refit of the A01 sufficient statistics."""
        del val_tasks
        tasks = list(train_tasks)
        if not tasks:
            raise ValueError("ReworkFrequencyPolicy.fit needs at least one train task")
        if hero_masks is not None and len(hero_masks) != len(tasks):
            raise ValueError("hero_masks length does not match train tasks")
        if sample_weights is not None and len(sample_weights) != len(tasks):
            raise ValueError("sample_weights length does not match train tasks")

        # Reuse A01's context/prior plumbing, then rebuild the statistics with
        # explicit weights so no code path can silently ignore an adjustment.
        super().fit(tasks, None)
        n_heroes = len(self.hero_ids)
        self.counts = np.zeros((2, 2, self.n_game_buckets, 6, n_heroes), dtype=np.float64)
        self.trans = np.zeros((2, n_heroes, n_heroes), dtype=np.float64)

        n_masked_labels = n_masked_prev = n_zero_weight = 0
        total_weight = 0.0
        for i, task in enumerate(tasks):
            weight = 1.0 if sample_weights is None else float(sample_weights[i])
            if not np.isfinite(weight) or weight <= 0.0:
                n_zero_weight += 1
                continue
            phase, side, bucket, role_fill = self._context(task)
            label = label_index_of(task)
            mask_row = None if hero_masks is None else np.asarray(hero_masks[i], dtype=bool)
            if mask_row is not None:
                if label < 0 or label >= n_heroes or not mask_row[label]:
                    n_masked_labels += 1
                    continue  # LEGACY decision: no expert action remains
            if 0 <= label < n_heroes:
                self.counts[phase, side, bucket, role_fill, label] += weight
                total_weight += weight
            prev = self._previous_own_hero(task)
            if prev is not None and 0 <= label < n_heroes:
                if mask_row is not None and not mask_row[prev]:
                    n_masked_prev += 1
                    continue  # previous stale action is LEGACY, not a transition cue
                self.trans[phase, prev, label] += weight
        if not self.counts.any():
            raise ValueError("all training decisions were masked / zero-weight")
        self._fitted = True
        self.adjustment_audit = {
            "n_train": int(len(tasks)),
            "n_masked_labels": int(n_masked_labels),
            "n_masked_previous_actions": int(n_masked_prev),
            "n_nonpositive_weights": int(n_zero_weight),
            "total_label_weight": float(total_weight),
            "used_hero_masks": hero_masks is not None,
            "used_sample_weights": sample_weights is not None,
        }
        return self
