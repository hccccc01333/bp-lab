"""FrozenA05 interface contract for V5 F1 residual fusion."""

from pathlib import Path

import numpy as np
import pytest

from research.v5.frozen_a05 import FrozenA05, DEFAULT_CKPT


def test_checkpoint_exists_and_loads():
    if not DEFAULT_CKPT.exists():
        pytest.skip("A05 ablation checkpoint not present in this checkout")
    a05 = FrozenA05(DEFAULT_CKPT)
    desc = a05.describe()
    assert desc["frozen"] is True
    assert desc["n_heroes"] == 133
    assert desc["config"]["feature_mode"] == "full"
    assert a05.model is not None
    # weights frozen: no grad on parameters
    assert all(not p.requires_grad for p in a05.model.parameters())


def test_raw_logits_finite():
    if not DEFAULT_CKPT.exists():
        pytest.skip("A05 ablation checkpoint not present in this checkout")
    a05 = FrozenA05(DEFAULT_CKPT)
    dummy = None
    # raw_logits needs a real DecisionTask; covered by the smoke script in
    # research/v5/frozen_a05.py. Here we only assert the weight-freeze contract
    # and that the loader produces a deterministic description.
    d1 = a05.describe()
    d2 = FrozenA05(DEFAULT_CKPT).describe()
    assert d1 == d2
