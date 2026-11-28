"""Shape/masking tests for the sequence-conditioned policy."""

from __future__ import annotations

import torch

from kplbp.env.draft import N_GLOBAL_FEATURES, N_HERO_FEATURES
from kplbp.rl.seq_policy import SeqDraftPolicy, SeqPolicyConfig


def test_seq_policy_forward_and_mask():
    n_heroes = 12
    max_steps = 5
    model = SeqDraftPolicy(
        SeqPolicyConfig(
            n_heroes=n_heroes,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0.0,
            max_steps=max_steps,
        )
    ).eval()
    b = 3
    prefix_heroes = torch.randint(0, n_heroes, (b, max_steps))
    prefix_heroes[:, 3:] = -1
    prefix_kind = torch.zeros(b, max_steps, dtype=torch.long)
    prefix_side = torch.zeros(b, max_steps, dtype=torch.long)
    seq_len = torch.tensor([0, 2, 3])
    hf = torch.rand(b, n_heroes, N_HERO_FEATURES)
    gf = torch.rand(b, N_GLOBAL_FEATURES)
    mask = torch.ones(b, n_heroes, dtype=torch.bool)
    mask[:, :2] = False
    with torch.no_grad():
        logits, value = model(prefix_heroes, prefix_kind, prefix_side, seq_len, hf, gf, mask)
    assert logits.shape == (b, n_heroes)
    assert value.shape == (b,)
    assert torch.all(logits[:, :2] <= -1e8)


def test_q_head_returns_action_values():
    n_heroes = 12
    max_steps = 5
    model = SeqDraftPolicy(
        SeqPolicyConfig(
            n_heroes=n_heroes,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0.0,
            max_steps=max_steps,
            use_q_head=True,
        )
    ).eval()
    b = 2
    prefix_heroes = torch.randint(0, n_heroes, (b, max_steps))
    prefix_kind = torch.zeros(b, max_steps, dtype=torch.long)
    prefix_side = torch.zeros(b, max_steps, dtype=torch.long)
    seq_len = torch.tensor([0, 2])
    hf = torch.rand(b, n_heroes, N_HERO_FEATURES)
    gf = torch.rand(b, N_GLOBAL_FEATURES)
    mask = torch.ones(b, n_heroes, dtype=torch.bool)
    mask[:, :2] = False
    with torch.no_grad():
        logits, value, q = model(
            prefix_heroes, prefix_kind, prefix_side, seq_len, hf, gf, mask, return_q=True
        )
    assert logits.shape == (b, n_heroes)
    assert value.shape == (b,)
    assert q.shape == (b, n_heroes)
    assert torch.all(q[:, :2] <= -1e8)
