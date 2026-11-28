"""Layer 4 — legal-action-constrained MCTS for the BP game tree.

The production path had no tree search (the only "MCTS" in the repo was a
depth-1 rerank in ``bench/``).  This implementation uses the existing
``DraftState`` transition API directly:

    * every edge is produced by ``state.legal_mask()`` — illegal heroes can
      never be visited;
    * node states are ``state.clone()`` + ``apply()`` — no parallel rule engine;
    * the opponent's continuation is sampled from
      :class:`kplbp.rl.response_model.OpponentResponseModel`;

The leaf evaluator is injected and MUST be treated as a proxy value; see
``kplbp.stack.value.PROXY_CAVEAT``.  No win-rate claim is made by this search.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import numpy as np

from ..rl.response_model import OpponentResponseModel


class ValueFn(Protocol):
    def __call__(self, state: Any, side: str) -> float: ...


@dataclass
class MCTSConfig:
    simulations: int = 32
    max_depth: int = 6
    rollout_depth: int = 4
    c_puct: float = 1.4
    temperature: float = 1.0
    top_k: int = 12
    seed: int = 20261121


@dataclass
class SearchResult:
    probs: np.ndarray
    visits: np.ndarray
    q_values: np.ndarray
    simulations: int
    root_value: float

    def best_hero_id(self, hero_ids: Sequence[int]) -> int:
        return int(hero_ids[int(np.argmax(self.probs))])


@dataclass
class _Node:
    state: Any
    parent: _Node | None = None
    action: int | None = None
    prior: float = 0.0
    children: dict[int, _Node] = field(default_factory=dict)
    n: int = 0
    w: float = 0.0

    @property
    def q(self) -> float:
        return self.w / self.n if self.n else 0.0


class MCTSSearch:
    """PUCT search over a framework-light draft state."""

    def __init__(self, value_fn: ValueFn,
                 response_model: OpponentResponseModel | None = None,
                 config: MCTSConfig | None = None):
        self.value_fn = value_fn
        self.response_model = response_model
        self.config = config or MCTSConfig()

    # -- internals ---------------------------------------------------------
    def _prior(self, state: Any) -> np.ndarray:
        obs = state.observe()
        h = len(obs.mask)
        if self.response_model is None:
            p = obs.mask.astype(np.float64)
        else:
            p = self.response_model.predict(obs)
        p = np.where(obs.mask, p, 0.0)
        total = p.sum()
        return p / total if total > 0 else obs.mask.astype(np.float64) / max(1, obs.mask.sum())

    def _expand(self, node: _Node) -> None:
        prior = self._prior(node.state)
        legal = np.flatnonzero(prior > 0)
        if self.config.top_k > 0 and len(legal) > self.config.top_k:
            legal = legal[np.argsort(-prior[legal])[: self.config.top_k]]
        for idx in legal:
            child_state = node.state.clone()
            child_state.apply(int(idx))
            node.children[int(idx)] = _Node(
                state=child_state, parent=node, action=int(idx),
                prior=float(prior[idx]),
            )

    @staticmethod
    def _puct_score(parent: _Node, child: _Node, c_puct: float) -> float:
        explore = c_puct * child.prior * np.sqrt(max(1, parent.n)) / (1 + child.n)
        return child.q + float(explore)

    def _select(self, node: _Node) -> _Node:
        return max(node.children.values(),
                   key=lambda c: self._puct_score(node, c, self.config.c_puct))

    def _rollout(self, state: Any, side: str, rng: np.random.Generator) -> float:
        s = state.clone()
        for _ in range(max(0, self.config.rollout_depth)):
            if getattr(s, "done", False):
                break
            obs = s.observe()
            p = self.response_model.predict(obs) if self.response_model is not None else None
            if p is not None and p.any():
                action = int(rng.choice(len(p), p=p))
            else:
                legal = np.flatnonzero(obs.mask)
                if len(legal) == 0:
                    break
                action = int(rng.choice(legal))
            s.apply(action)
        return float(self.value_fn(s, side))

    # -- public API --------------------------------------------------------
    def search(self, state: Any, simulations: int | None = None,
               temperature: float | None = None) -> SearchResult:
        cfg = self.config
        n_sims = int(simulations if simulations is not None else cfg.simulations)
        if n_sims <= 0:
            raise ValueError("simulations must be positive")
        rng = np.random.default_rng(cfg.seed)
        root_side = state.current_side
        root = _Node(state=state.clone())

        for _ in range(n_sims):
            node = root
            depth = 0
            # Selection: descend while the subtree is fully expanded.
            while (node.children and not node.state.done and depth < cfg.max_depth
                   and all(child.n > 0 for child in node.children.values())):
                node = self._select(node)
                depth += 1
            # Expansion: create legal children once per node.
            if not node.state.done and depth < cfg.max_depth and not node.children:
                self._expand(node)
            # Simulation: prefer an unvisited child, otherwise roll out.
            if node.children and not node.state.done:
                unvisited = [c for c in node.children.values() if c.n == 0]
                if unvisited:
                    priors = np.asarray([c.prior for c in unvisited], dtype=np.float64)
                    priors /= max(1e-12, priors.sum())
                    node = unvisited[int(rng.choice(len(unvisited), p=priors))]
                else:
                    node = self._select(node)
            value = (float(self.value_fn(node.state, root_side))
                     if node.state.done else self._rollout(node.state, root_side, rng))
            # Backpropagation: all values are stored from the root side.
            cur: _Node | None = node
            while cur is not None:
                cur.n += 1
                cur.w += value
                cur = cur.parent

        n_heroes = len(state.legal_mask())
        visits = np.zeros(n_heroes, dtype=np.int32)
        q_values = np.zeros(n_heroes, dtype=np.float64)
        for idx, child in root.children.items():
            visits[idx] = child.n
            q_values[idx] = child.q
        legal = state.legal_mask()
        probs = np.zeros(n_heroes, dtype=np.float64)
        logits = np.log(visits.astype(np.float64) + 1e-6) / max(1e-6,
            float(temperature if temperature is not None else cfg.temperature))
        sel = np.flatnonzero(legal)
        if len(sel):
            shifted = logits[sel] - logits[sel].max()
            e = np.exp(shifted)
            probs[sel] = e / e.sum()
        return SearchResult(
            probs=probs, visits=visits, q_values=q_values,
            simulations=n_sims, root_value=root.q,
        )
