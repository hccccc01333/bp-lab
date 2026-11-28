"""Opponent pool for self-play and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..env.draft import DraftObservation
from .policy import DraftPolicy, clone_policy


class RandomOpponent:
    name = "random"

    def act(self, obs: DraftObservation, rng: np.random.Generator) -> int:
        legal = np.flatnonzero(obs.mask)
        if len(legal) == 0:
            raise RuntimeError("no legal action")
        return int(rng.choice(legal))


class MetaOpponent:
    """Prior policy: contested heroes + role coverage."""

    name = "meta"

    def __init__(self, temperature: float = 0.7, role_bonus: float = 0.6, deterministic: bool = False):
        self.temperature = float(temperature)
        self.role_bonus = float(role_bonus)
        self.deterministic = bool(deterministic)

    def scores(self, obs: DraftObservation) -> np.ndarray:
        hf = obs.hero_features
        meta_pick = hf[:, 7]
        meta_ban = hf[:, 8]
        roles = hf[:, 9:15]
        own_pick = hf[:, 1]
        role_counts = own_pick @ roles  # (6,)
        if obs.action_type == "pick":
            need = np.clip(1.0 - role_counts, 0.0, 1.0)
            hero_need = roles @ need
            scores = meta_pick + self.role_bonus * hero_need
        else:
            scores = meta_ban + 0.35 * meta_pick
        return scores.astype(np.float64)

    def act(self, obs: DraftObservation, rng: np.random.Generator) -> int:
        scores = self.scores(obs)
        if self.deterministic:
            scores = np.where(obs.mask, scores, -1e12)
            return int(np.argmax(scores))
        # Gumbel-softmax sampling keeps the baseline stochastic while
        # respecting the meta ordering on average.
        scores = scores / max(self.temperature, 1e-6)
        scores = scores + rng.gumbel(size=scores.shape)
        scores = np.where(obs.mask, scores, -1e12)
        # Stable softmax; sample.
        scores -= scores.max()
        p = np.exp(scores)
        p = p / p.sum()
        return int(rng.choice(len(p), p=p))


class NeuralOpponent:
    def __init__(
        self,
        policy: DraftPolicy,
        name: str = "neural",
        deterministic: bool = False,
        eval_mode: bool = False,
    ):
        self.policy = policy
        self.name = name
        self.deterministic = bool(deterministic)
        # Snapshots are standalone clones; the live self-play policy is shared
        # with the learner and must not be switched to eval mode here.
        if eval_mode:
            self.policy.eval()

    def act(self, obs: DraftObservation, rng: np.random.Generator) -> int:
        action, _, _, _ = self.policy.act(obs, deterministic=self.deterministic)
        return int(action[0])


@dataclass
class SnapshotPool:
    max_size: int = 8
    opponents: list[NeuralOpponent] = field(default_factory=list)

    def maybe_add(self, policy: DraftPolicy, update: int, every: int) -> bool:
        if every > 0 and update % every == 0:
            self.opponents.append(
                NeuralOpponent(clone_policy(policy), name=f"snap{update}", eval_mode=True)
            )
            if len(self.opponents) > self.max_size:
                self.opponents.pop(0)
            return True
        return False

    def sample(self, rng: np.random.Generator) -> NeuralOpponent | None:
        if not self.opponents:
            return None
        return self.opponents[int(rng.integers(len(self.opponents)))]

    def __len__(self) -> int:
        return len(self.opponents)


class ValueGreedyOpponent:
    """Non-RL search baseline: greedily maximise the draft-value model."""

    name = "value_greedy"

    def __init__(self, value_model, role_bonus: float = 0.6, deterministic: bool = True):
        self.value_model = value_model
        self.role_bonus = float(role_bonus)
        self.deterministic = bool(deterministic)

    def act(self, obs: DraftObservation, rng: np.random.Generator) -> int:
        hf = obs.hero_features
        roles = hf[:, 9:15]
        own_pick = hf[:, 1]
        role_counts = own_pick @ roles
        need = np.clip(1.0 - role_counts, 0.0, 1.0)
        hero_need = roles @ need
        scores = self.value_model.hero_value.astype(np.float64).copy()
        if obs.action_type == "pick":
            scores = scores + self.role_bonus * hero_need
        else:
            scores = scores + 0.2 * hf[:, 8]
        scores = np.where(obs.mask, scores, -1e12)
        if self.deterministic:
            return int(np.argmax(scores))
        scores = scores - scores.max()
        p = np.exp(scores / 0.5)
        p = p / p.sum()
        return int(rng.choice(len(p), p=p))
