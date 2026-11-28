"""Tests for the inference-time PPO + BC logit blend."""

from __future__ import annotations

import torch

from kplbp.env.draft import DraftObservation, N_GLOBAL_FEATURES, N_HERO_FEATURES
from kplbp.rl.policy import BlendedPolicy, DraftPolicy, PolicyConfig


def _policy(n_heroes: int, seed: int) -> DraftPolicy:
    torch.manual_seed(seed)
    return DraftPolicy(
        PolicyConfig(n_heroes=n_heroes, use_prior=False, d_hero=4, d_hidden=8, n_layers=1)
    ).eval()


def test_blend_is_weighted_logits():
    n_heroes = 12
    a, b = _policy(n_heroes, 1), _policy(n_heroes, 2)
    blend = BlendedPolicy(a, b, 0.25).eval()
    hf = torch.rand(3, n_heroes, N_HERO_FEATURES)
    gf = torch.rand(3, N_GLOBAL_FEATURES)
    mask = torch.ones(3, n_heroes, dtype=torch.bool)
    with torch.no_grad():
        out, value = blend(hf, gf, mask)
        la, va = a(hf, gf, mask)
        lb, vb = b(hf, gf, mask)
    assert torch.allclose(out, 0.75 * la + 0.25 * lb, atol=1e-6)
    assert torch.allclose(value, 0.75 * va + 0.25 * vb, atol=1e-6)


def test_blend_extremes_and_legal_action():
    n_heroes = 10
    a, b = _policy(n_heroes, 3), _policy(n_heroes, 4)
    hf = torch.rand(1, n_heroes, N_HERO_FEATURES)
    gf = torch.rand(1, N_GLOBAL_FEATURES)
    mask = torch.ones(1, n_heroes, dtype=torch.bool)
    mask[0, :5] = False
    with torch.no_grad():
        la, _ = a(hf, gf, mask)
        lb, _ = b(hf, gf, mask)
        full_a, _ = BlendedPolicy(a, b, 0.0).eval()(hf, gf, mask)
        full_b, _ = BlendedPolicy(a, b, 1.0).eval()(hf, gf, mask)
    assert torch.allclose(full_a, la, atol=1e-6)
    assert torch.allclose(full_b, lb, atol=1e-6)
    obs = DraftObservation(
        hero_features=hf[0].numpy(),
        global_features=gf[0].numpy(),
        mask=mask[0].numpy(),
        action_type="ban",
        side="blue",
        action_index=0,
    )
    action, _, _, _ = BlendedPolicy(a, b, 0.5).eval().act(obs, deterministic=True)
    assert int(action[0]) >= 5


def test_phase_blend_uses_phase_weights():
    from kplbp.rl.policy import PhaseBlendedPolicy

    n_heroes = 10
    a, b = _policy(n_heroes, 5), _policy(n_heroes, 6)
    weights = [1.0, 0.7, 1.0, 0.5]
    blend = PhaseBlendedPolicy(a, b, weights, temperature=1.2).eval()
    hf = torch.rand(4, n_heroes, N_HERO_FEATURES)
    gf = torch.zeros(4, N_GLOBAL_FEATURES)
    gf[:, 15] = torch.tensor([0.0, 1 / 3, 2 / 3, 1.0])  # ban1, pick1, ban2, pick2
    mask = torch.ones(4, n_heroes, dtype=torch.bool)
    with torch.no_grad():
        out, _ = blend(hf, gf, mask)
        la, _ = a(hf, gf, mask)
        lb, _ = b(hf, gf, mask)
    for i, w in enumerate(weights):
        expected = ((1 - w) * la[i] + w * lb[i]) / 1.2
        assert torch.allclose(out[i], expected, atol=1e-6)
