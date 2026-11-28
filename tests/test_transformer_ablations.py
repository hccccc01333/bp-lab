"""Focused tests for A05 feature modes and attention masking."""

from __future__ import annotations

import numpy as np
import torch

from research.benchmarks import build_benchmark
from research.methods.deep_learning.transformer import TransformerPolicy, _TinyTransformer


def test_padding_query_rows_do_not_produce_nan_hidden_states() -> None:
    torch.manual_seed(42)
    model = _TinyTransformer(
        n_heroes=8,
        context_dim=6,
        d_model=16,
        nhead=2,
        n_layers=1,
        max_len=4,
    )
    captured: list[torch.Tensor] = []
    handle = model.encoder.register_forward_hook(
        lambda _module, _args, output: captured.append(output.detach().clone())
    )
    prefix = torch.full((3, 4), model.pad_index, dtype=torch.long)
    context = torch.zeros(3, 6)
    query_position = torch.zeros(3, dtype=torch.long)
    logits = model(prefix, context, query_position)
    handle.remove()
    assert len(captured) == 1
    assert torch.isfinite(captured[0]).all()
    assert torch.isfinite(logits).all()


def test_context_only_fit_predict_and_reload_remains_finite() -> None:
    bundle = build_benchmark(
        split="test",
        synthetic=True,
        n_decisions=8,
        sample_limit=8,
        seed=42,
    )
    policy = TransformerPolicy(
        d_model=16,
        n_layers=1,
        nhead=2,
        max_len=6,
        epochs=1,
        batch_size=8,
        seed=42,
        feature_mode="context_only",
    )
    policy.fit(list(bundle.train), list(bundle.val))
    prediction = policy.predict(bundle.test[0])
    assert np.isfinite(prediction.scores).all()
    assert prediction.meta["feature_mode"] == "context_only"
    path = policy.save("unused_context_only.pt")
    try:
        restored = TransformerPolicy().load(path)
        restored_prediction = restored.predict(bundle.test[0])
        np.testing.assert_allclose(restored_prediction.scores, prediction.scores, rtol=0, atol=0)
    finally:
        path.unlink(missing_ok=True)
