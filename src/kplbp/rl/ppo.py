"""Maskable PPO update."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, kl_divergence

from ..env.draft import DraftObservation
from .policy import DraftPolicy


@dataclass
class Rollout:
    hero_features: list[np.ndarray] = field(default_factory=list)
    global_features: list[np.ndarray] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    dones: list[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.actions)

    def add(self, obs: DraftObservation, action: int, log_prob: float, value: float) -> int:
        self.hero_features.append(obs.hero_features)
        self.global_features.append(obs.global_features)
        self.masks.append(obs.mask)
        self.actions.append(int(action))
        self.log_probs.append(float(log_prob))
        self.values.append(float(value))
        self.rewards.append(0.0)
        self.dones.append(0.0)
        return len(self.actions) - 1

    def extend(self, other: "Rollout") -> None:
        self.hero_features.extend(other.hero_features)
        self.global_features.extend(other.global_features)
        self.masks.extend(other.masks)
        self.actions.extend(other.actions)
        self.log_probs.extend(other.log_probs)
        self.values.extend(other.values)
        self.rewards.extend(other.rewards)
        self.dones.extend(other.dones)

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "hero_features": np.stack(self.hero_features).astype(np.float32),
            "global_features": np.stack(self.global_features).astype(np.float32),
            "masks": np.stack(self.masks).astype(bool),
            "actions": np.asarray(self.actions, dtype=np.int64),
            "log_probs": np.asarray(self.log_probs, dtype=np.float32),
            "values": np.asarray(self.values, dtype=np.float32),
            "rewards": np.asarray(self.rewards, dtype=np.float32),
            "dones": np.asarray(self.dones, dtype=np.float32),
        }


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 256
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    normalize_advantage: bool = True
    prior_coef: float = 0.0
    prior_temperature: float = 0.7
    bc_coef: float = 0.0


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        next_value = 0.0 if dones[t] else (values[t + 1] if t + 1 < T else 0.0)
        delta = rewards[t] + gamma * next_value * (1.0 - dones[t]) - values[t]
        last = delta + gamma * lam * (1.0 - dones[t]) * last
        advantages[t] = last
    returns = advantages + values
    return advantages, returns


class PPOUpdater:
    def __init__(self, policy: DraftPolicy, config: PPOConfig, anchor: DraftPolicy | None = None):
        self.policy = policy
        self.config = config
        self.anchor = anchor
        if self.anchor is not None:
            self.anchor.eval()
            for p in self.anchor.parameters():
                p.requires_grad_(False)
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=config.lr)
        self.loss_fn = nn.MSELoss()

    def update(self, rollout: Rollout) -> dict[str, float]:
        data = rollout.arrays()
        advantages, returns = compute_gae(
            data["rewards"], data["values"], data["dones"], self.config.gamma, self.config.lam
        )
        if self.config.normalize_advantage and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        hf = torch.as_tensor(data["hero_features"])
        gf = torch.as_tensor(data["global_features"])
        masks = torch.as_tensor(data["masks"])
        actions = torch.as_tensor(data["actions"])
        old_logp = torch.as_tensor(data["log_probs"])
        adv_t = torch.as_tensor(advantages)
        ret_t = torch.as_tensor(returns)

        n = len(actions)
        idx = np.arange(n)
        metrics: dict[str, list[float]] = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_frac": [],
            "prior_kl": [],
            "bc_kl": [],
        }
        stop = False
        for _ in range(self.config.epochs):
            np.random.shuffle(idx)
            for start in range(0, n, self.config.minibatch):
                mb = idx[start : start + self.config.minibatch]
                mb_t = torch.as_tensor(mb)
                prior_logits = (
                    self.policy.prior_logits(hf[mb_t], gf[mb_t], masks[mb_t])
                    if self.policy.config.use_prior
                    else None
                )
                logits, values = self.policy.forward(
                    hf[mb_t], gf[mb_t], masks[mb_t], prior=prior_logits
                )
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(actions[mb_t])
                entropy = dist.entropy()
                ratio = torch.exp(new_logp - old_logp[mb_t])
                surr1 = ratio * adv_t[mb_t]
                surr2 = torch.clamp(ratio, 1.0 - self.config.clip, 1.0 + self.config.clip) * adv_t[mb_t]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = self.loss_fn(values, ret_t[mb_t])
                entropy_mean = entropy.mean()
                if self.config.prior_coef > 0:
                    if prior_logits is None:
                        prior_logits = self.policy.prior_logits(hf[mb_t], gf[mb_t], masks[mb_t])
                    prior_kl = kl_divergence(dist, Categorical(logits=prior_logits)).mean()
                else:
                    prior_kl = torch.zeros((), dtype=torch.float32)
                if self.config.bc_coef > 0 and self.anchor is not None:
                    with torch.no_grad():
                        anchor_logits, _ = self.anchor.forward(
                            hf[mb_t], gf[mb_t], masks[mb_t], prior=None
                        )
                    bc_kl = kl_divergence(dist, Categorical(logits=anchor_logits)).mean()
                else:
                    bc_kl = torch.zeros((), dtype=torch.float32)
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy_mean
                    + self.config.prior_coef * prior_kl
                    + self.config.bc_coef * bc_kl
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - (new_logp - old_logp[mb_t])).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > self.config.clip).float().mean().item()
                metrics["policy_loss"].append(policy_loss.item())
                metrics["value_loss"].append(value_loss.item())
                metrics["entropy"].append(entropy_mean.item())
                metrics["approx_kl"].append(approx_kl)
                metrics["clip_frac"].append(clip_frac)
                metrics["prior_kl"].append(float(prior_kl.item()))
                metrics["bc_kl"].append(float(bc_kl.item()))
            if self.config.target_kl > 0 and np.mean(metrics["approx_kl"]) > 1.5 * self.config.target_kl:
                stop = True
                break

        out = {k: float(np.mean(v)) for k, v in metrics.items() if v}
        out["early_stop"] = 1.0 if stop else 0.0
        out["n_transitions"] = float(n)
        out["mean_reward"] = float(data["rewards"].mean())
        out["mean_return"] = float(returns.mean())
        return out
