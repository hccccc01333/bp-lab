"""Hero-token policy with action masking and a residual meta prior.

The policy sees one token per hero in the action space.  Each token combines a
learned hero embedding with the dynamic draft features (available, own/opp
pick, bans, series-used, meta prior, role).  A global context vector (side,
phase, game index, series score, ...) modulates every token.  The output is a
logit per hero and a scalar value from the acting side's perspective.

The final logits are::

    logits = neural_logits + prior_scale * meta_prior_logits

so the untrained policy is the historical meta, not a uniform random policy.
``prior_scale`` is learnable; PPO can deviate when the reward supports it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from ..env.draft import DraftObservation, N_GLOBAL_FEATURES, N_HERO_FEATURES
from .prior import meta_prior_logits


@dataclass
class PolicyConfig:
    n_heroes: int
    n_hero_features: int = N_HERO_FEATURES
    n_global_features: int = N_GLOBAL_FEATURES
    d_hero: int = 16
    d_hidden: int = 64
    n_layers: int = 2
    dropout: float = 0.0
    use_prior: bool = True
    prior_temperature: float = 0.35
    prior_role_bonus: float = 0.8


def _mlp(in_dim: int, hidden: int, out_dim: int, n_layers: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.ReLU()]
    for _ in range(max(0, n_layers - 1)):
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers += [nn.Linear(hidden, hidden), nn.ReLU()]
    layers.append(nn.Linear(hidden, out_dim))
    return nn.Sequential(*layers)


class DraftPolicy(nn.Module):
    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.config = config
        c = config
        self.hero_embedding = nn.Embedding(c.n_heroes, c.d_hero)
        self.hero_encoder = _mlp(
            c.d_hero + c.n_hero_features, c.d_hidden, c.d_hidden, c.n_layers, c.dropout
        )
        self.global_encoder = _mlp(
            c.n_global_features, c.d_hidden, c.d_hidden, c.n_layers, c.dropout
        )
        self.token_encoder = nn.Sequential(
            nn.Linear(2 * c.d_hidden, c.d_hidden),
            nn.ReLU(),
            nn.Linear(c.d_hidden, c.d_hidden),
            nn.ReLU(),
        )
        self.logit_head = nn.Linear(c.d_hidden, 1)
        self.value_head = nn.Sequential(
            nn.Linear(2 * c.d_hidden, c.d_hidden),
            nn.ReLU(),
            nn.Linear(c.d_hidden, 1),
        )
        # Start with the prior as the policy; the neural residual starts small.
        nn.init.orthogonal_(self.logit_head.weight, gain=0.01)
        nn.init.zeros_(self.logit_head.bias)
        self.prior_scale = nn.Parameter(torch.tensor(1.0))

    # -- prior ------------------------------------------------------------
    def prior_logits(
        self,
        hero_features: torch.Tensor,
        global_features: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return meta_prior_logits(
            hero_features,
            global_features,
            mask,
            temperature=self.config.prior_temperature,
            role_bonus=self.config.prior_role_bonus,
        )

    # -- core -------------------------------------------------------------
    def forward(
        self,
        hero_features: torch.Tensor,  # (B, H, F)
        global_features: torch.Tensor,  # (B, G)
        mask: torch.Tensor,  # (B, H) bool
        prior: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, H, _ = hero_features.shape
        emb = self.hero_embedding.weight.unsqueeze(0).expand(B, -1, -1)
        tokens = self.hero_encoder(torch.cat([emb, hero_features], dim=-1))
        ctx = self.global_encoder(global_features)
        tokens = self.token_encoder(torch.cat([tokens, ctx.unsqueeze(1).expand(-1, H, -1)], dim=-1))
        logits = self.logit_head(tokens).squeeze(-1)
        if self.config.use_prior and prior is not None:
            logits = logits + self.prior_scale * prior
        logits = logits.masked_fill(~mask, -1e9)

        mask_f = mask.float().unsqueeze(-1)
        pooled = (tokens * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        value = self.value_head(torch.cat([pooled, ctx], dim=-1)).squeeze(-1)
        return logits, value

    # -- acting -----------------------------------------------------------
    @staticmethod
    def _to_tensors(
        observations: Sequence[DraftObservation],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hf = torch.as_tensor(
            np.stack([o.hero_features for o in observations]), dtype=torch.float32
        )
        gf = torch.as_tensor(
            np.stack([o.global_features for o in observations]), dtype=torch.float32
        )
        mask = torch.as_tensor(np.stack([o.mask for o in observations]), dtype=torch.bool)
        return hf, gf, mask

    @torch.no_grad()
    def act(
        self,
        observations: DraftObservation | Sequence[DraftObservation],
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        single = isinstance(observations, DraftObservation)
        obs_list = [observations] if single else list(observations)
        hf, gf, mask = self._to_tensors(obs_list)
        prior = self.prior_logits(hf, gf, mask) if self.config.use_prior else None
        logits, value = self.forward(hf, gf, mask, prior=prior)
        if not mask.any(dim=1).all():
            raise RuntimeError("policy received an observation with no legal action")
        dist = Categorical(logits=logits)
        action = logits.argmax(dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        if single:
            return (
                action.numpy().reshape(-1),
                log_prob.numpy().reshape(-1),
                value.numpy().reshape(-1),
                entropy.numpy().reshape(-1),
            )
        return action.numpy(), log_prob.numpy(), value.numpy(), entropy.numpy()

    def evaluate_actions(
        self,
        hero_features: torch.Tensor,
        global_features: torch.Tensor,
        mask: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prior = self.prior_logits(hero_features, global_features, mask) if self.config.use_prior else None
        logits, value = self.forward(hero_features, global_features, mask, prior=prior)
        dist = Categorical(logits=logits)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value

    # -- persistence ------------------------------------------------------
    def save(self, path: Path) -> None:
        torch.save({"config": asdict(self.config), "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: Path, map_location: str | torch.device = "cpu") -> "DraftPolicy":
        payload = torch.load(path, map_location=map_location, weights_only=True)
        policy = cls(PolicyConfig(**payload["config"]))
        policy.load_state_dict(payload["state_dict"])
        policy.eval()
        return policy


def clone_policy(policy: DraftPolicy) -> DraftPolicy:
    clone = DraftPolicy(PolicyConfig(**asdict(policy.config)))
    clone.load_state_dict(policy.state_dict())
    clone.eval()
    return clone


class BlendedPolicy(nn.Module):
    """Inference-time logit blend of two policies (e.g. PPO + BC prior)."""

    def __init__(self, a: DraftPolicy, b: DraftPolicy, weight: float = 0.5):
        super().__init__()
        self.a = a
        self.b = b
        self.weight = float(weight)
        self.config = a.config

    def _logits(self, policy: DraftPolicy, hf, gf, mask):
        prior = policy.prior_logits(hf, gf, mask) if policy.config.use_prior else None
        return policy.forward(hf, gf, mask, prior=prior)

    def forward(self, hf, gf, mask, prior=None):
        la, va = self._logits(self.a, hf, gf, mask)
        lb, vb = self._logits(self.b, hf, gf, mask)
        return (1.0 - self.weight) * la + self.weight * lb, (1.0 - self.weight) * va + self.weight * vb

    @torch.no_grad()
    def act(
        self,
        observations: DraftObservation | Sequence[DraftObservation],
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        single = isinstance(observations, DraftObservation)
        obs_list = [observations] if single else list(observations)
        hf, gf, mask = DraftPolicy._to_tensors(obs_list)
        logits, value = self.forward(hf, gf, mask)
        if not mask.any(dim=1).all():
            raise RuntimeError("policy received an observation with no legal action")
        dist = Categorical(logits=logits)
        action = logits.argmax(dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        if single:
            return (
                action.numpy().reshape(-1),
                log_prob.numpy().reshape(-1),
                value.numpy().reshape(-1),
                entropy.numpy().reshape(-1),
            )
        return action.numpy(), log_prob.numpy(), value.numpy(), entropy.numpy()


class PhaseBlendedPolicy(BlendedPolicy):
    """Blend with a separate BC weight for each draft phase.

    Phase is read from global feature 15 (``phase / 3``), so the weights are
    ``[ban1, pick1, ban2, pick2]``.  ``temperature`` only affects probability
    calibration, not the top-k ranking.
    """

    def __init__(
        self,
        a: DraftPolicy,
        b: DraftPolicy,
        weights: Sequence[float],
        temperature: float = 1.0,
    ):
        super().__init__(a, b, 0.5)
        if len(weights) != 4:
            raise ValueError("phase weights must have 4 entries")
        self.phase_weights = tuple(float(w) for w in weights)
        self.temperature = float(temperature)

    def forward(self, hf, gf, mask, prior=None):
        la, va = self._logits(self.a, hf, gf, mask)
        lb, vb = self._logits(self.b, hf, gf, mask)
        phase = torch.clamp(torch.round(gf[:, 15] * 3.0).long(), 0, 3)
        w = torch.tensor(self.phase_weights, device=gf.device, dtype=la.dtype)[phase].unsqueeze(1)
        logits = (1.0 - w) * la + w * lb
        value = (1.0 - w) * va + w * vb
        return logits / max(self.temperature, 1e-6), value
