"""Shared feature extraction, masking and persistence helpers for A01-A05.

Every coach-action method in the Algorithm Zoo consumes
:class:`kplbp.bench.tasks.DecisionTask` objects and returns a probability
distribution over the *full legal pool*.  This module centralises the common
plumbing so the difference between methods is the learning algorithm, not
incidental feature code.

No function here calls an external service or touches the network.

Validity caveat
---------------
With the V1 benchmark, ``HeroTable.meta_pick_rate`` and ``meta_ban_rate``
originate from ``heroes.parquet`` over the *full* corpus and carry as-of
leakage.  V2/V3/V4 benchmarks replace them with lagged as-of rates and tag
each task with ``meta["meta_rate_mode"]``; :func:`make_prediction` derives
``Prediction.meta["meta_rate_asof_leak"]`` from that tag instead of assuming
V1 forever.
Which corpus is considered valid is a policy of the benchmark layer, not of
an individual method.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research.core.interfaces import Prediction, from_prob_vector


# ---------------------------------------------------------------------------
# task accessors
# ---------------------------------------------------------------------------


def legal_mask_of(task: Any) -> np.ndarray:
    """Return the authoritative boolean legal-action mask of ``task``."""
    return np.asarray(task.legal_mask, dtype=bool)


def hero_ids_of(task: Any) -> tuple[int, ...]:
    """Return hero IDs aligned with the action space of ``task``."""
    return tuple(int(h) for h in task.state.hero_table.hero_ids)


def label_index_of(task: Any) -> int:
    """Return the coach label as an index into the hero action space."""
    return int(task.expert_index)


# ---------------------------------------------------------------------------
# feature extraction
# ---------------------------------------------------------------------------


def _context_features(task: Any) -> np.ndarray:
    """Compact scalar context: side/phase one-hots, hand/game bucket, counts."""
    side = str(getattr(task, "side", "blue"))
    side_red = 1.0 if side == "red" else 0.0
    phase = str(getattr(task, "phase", "ban"))
    phase_pick = 1.0 if phase == "pick" else 0.0
    try:
        game_index = int(getattr(task, "game_index", 1))
    except (TypeError, ValueError):
        game_index = 1
    game_bucket = np.zeros(5, dtype=np.float64)
    game_bucket[min(max(game_index, 1), 5) - 1] = 1.0
    try:
        hand_index = float(getattr(task, "hand_index", 0))
    except (TypeError, ValueError):
        hand_index = 0.0
    state = task.state
    own_picks = len(state.picks(side)) if hasattr(state, "picks") else 0
    own_bans = len(state.bans(side)) if hasattr(state, "bans") else 0
    return np.array(
        [
            1.0 - side_red,
            side_red,
            1.0 - phase_pick,
            phase_pick,
            hand_index / 20.0,
            *game_bucket,
            own_picks / 5.0,
            own_bans / 5.0,
        ],
        dtype=np.float64,
    )


def _role_complement_features(task: Any, n_heroes: int) -> np.ndarray:
    """Per-hero role-complement statistics relative to own-side picks."""
    table = task.state.hero_table
    role_onehot = np.asarray(table.role_onehot, dtype=np.float64)
    if role_onehot.ndim != 2 or role_onehot.shape[0] < n_heroes:
        return np.zeros((n_heroes, 3), dtype=np.float64)
    hero_role = np.argmax(role_onehot, axis=1)
    pos = {int(h): i for i, h in enumerate(table.hero_ids)}
    side = str(getattr(task, "side", "blue"))
    own_picks = list(task.state.picks(side)) if hasattr(task.state, "picks") else []
    own_roles = [int(hero_role[pos[int(h)]]) for h in own_picks if int(h) in pos]
    counts = np.zeros(n_heroes, dtype=np.float64)
    for role in own_roles:
        counts += (hero_role == role).astype(np.float64)
    missing = (counts == 0).astype(np.float64)
    frac = counts / max(1.0, float(len(own_roles)))
    return np.column_stack([counts, missing, frac])


def build_hero_features(task: Any) -> np.ndarray:
    """Build a per-(task, hero) feature matrix of shape ``(H, F)``.

    Reuses the observation arrays (dynamic hero flags, meta rates, role
    one-hot, global features) and appends role-complement features plus
    compact context one-hots.  Used as the training/inference matrix of the
    A02 pairwise ranker.
    """
    obs = task.observation()
    hero_feats = np.asarray(obs.hero_features, dtype=np.float64)
    global_feats = np.asarray(obs.global_features, dtype=np.float64)
    n_heroes = hero_feats.shape[0]
    role_comp = _role_complement_features(task, n_heroes)
    ctx = _context_features(task)
    return np.concatenate(
        [
            hero_feats,
            np.tile(global_feats, (n_heroes, 1)),
            role_comp,
            np.tile(ctx, (n_heroes, 1)),
        ],
        axis=1,
    )


def draft_context(task: Any) -> np.ndarray:
    """Pooled draft context vector ``(C,)`` shared by A03, A04 and A05.

    Combines the observation's global features with the own-side role
    distribution and the compact context one-hots.  Deterministic and free of
    learned parameters.
    """
    obs = task.observation()
    global_feats = np.asarray(obs.global_features, dtype=np.float64)
    table = task.state.hero_table
    role_onehot = np.asarray(table.role_onehot, dtype=np.float64)
    n_roles = role_onehot.shape[1] if role_onehot.ndim == 2 else 0
    hero_role = np.argmax(role_onehot, axis=1) if role_onehot.ndim == 2 else np.array([], dtype=int)
    pos = {int(h): i for i, h in enumerate(table.hero_ids)}
    side = str(getattr(task, "side", "blue"))
    own_picks = list(task.state.picks(side)) if hasattr(task.state, "picks") else []
    counts = np.zeros(n_roles, dtype=np.float64)
    for h in own_picks:
        if int(h) in pos:
            counts[hero_role[pos[int(h)]]] += 1.0
    counts /= max(1.0, float(len(own_picks)))
    missing = (counts == 0).astype(np.float64)
    return np.concatenate([global_feats, counts, missing, _context_features(task)])


def hero_static_features(task: Any) -> np.ndarray:
    """Static per-hero features ``(H, R + 2)``: role one-hot + meta rates."""
    table = task.state.hero_table
    return np.column_stack(
        [
            np.asarray(table.role_onehot, dtype=np.float64),
            np.asarray(table.meta_pick_rate, dtype=np.float64),
            np.asarray(table.meta_ban_rate, dtype=np.float64),
        ]
    )


def action_prefix(task: Any, max_len: int = 12) -> list[int]:
    """Chronological hero indices already decided in this game.

    Prefers ``state.sequence`` (DraftState); falls back to the pick lists of
    BlindPickState.  Returns at most the last ``max_len`` actions so a short
    prefix cannot break the transformer window.
    """
    state = task.state
    table = state.hero_table
    pos = {int(h): i for i, h in enumerate(table.hero_ids)}
    prefix: list[int] = []
    sequence = getattr(state, "sequence", None)
    if sequence is not None:
        picks = {s: list(state.picks(s)) for s in ("blue", "red")}
        bans = {s: list(state.bans(s)) for s in ("blue", "red")}
        step = int(getattr(state, "step", 0))
        for action, side in sequence[:step]:
            bucket = picks[side] if action == "pick" else bans[side]
            if not bucket:
                continue
            hero = bucket.pop(0)
            if int(hero) in pos:
                prefix.append(pos[int(hero)])
    else:
        for side in ("blue", "red"):
            for hero in state.picks(side):
                if int(hero) in pos:
                    prefix.append(pos[int(hero)])
    return prefix[-max_len:]


def align_hero_rows(
    matrix: np.ndarray,
    source_ids: Sequence[int],
    target_ids: Sequence[int],
) -> np.ndarray:
    """Reorder rows of ``matrix`` from ``source_ids`` to ``target_ids``.

    Unknown target heroes receive a zero row.  Returns ``matrix`` unchanged
    when the ID sequences already match (the common case).
    """
    matrix = np.asarray(matrix)
    if tuple(int(h) for h in source_ids) == tuple(int(h) for h in target_ids):
        return matrix
    pos = {int(h): i for i, h in enumerate(source_ids)}
    out = np.zeros((len(target_ids), *matrix.shape[1:]), dtype=matrix.dtype)
    for j, hero in enumerate(target_ids):
        i = pos.get(int(hero))
        if i is not None:
            out[j] = matrix[i]
    return out


# ---------------------------------------------------------------------------
# numeric helpers
# ---------------------------------------------------------------------------


def masked_probs(
    scores: np.ndarray,
    legal_mask: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """Stable softmax over the legal subset only, zero mass elsewhere."""
    scores = np.asarray(scores, dtype=np.float64)
    mask = np.asarray(legal_mask, dtype=bool)
    out = np.zeros_like(scores)
    if not mask.any():
        return out
    temp = max(float(temperature), 1e-6)
    z = np.where(mask, scores / temp, -np.inf)
    z = z - np.max(z[mask])
    exp = np.where(mask, np.exp(z), 0.0)
    total = float(exp.sum())
    if total <= 0.0 or not np.isfinite(total):
        out[mask] = 1.0 / int(mask.sum())
    else:
        out[mask] = exp[mask] / total
    return out


def listwise_softmax_loss(
    scores: np.ndarray,
    legal_mask: np.ndarray,
    target_index: int,
) -> tuple[float, np.ndarray]:
    """Listwise softmax cross-entropy and its gradient w.r.t. ``scores``.

    The gradient is ``softmax - one_hot`` restricted to the legal actions,
    which makes it drop-in for the numpy listwise optimisers of A03/A04.
    """
    mask = np.asarray(legal_mask, dtype=bool)
    probs = masked_probs(scores, mask)
    target = int(target_index)
    if not mask[target]:
        legal = np.flatnonzero(mask)
        target = int(legal[int(np.argmax(probs[legal]))]) if legal.size else 0
    loss = float(-np.log(max(float(probs[target]), 1e-12)))
    grad = probs.copy()
    grad[target] -= 1.0
    grad[~mask] = 0.0
    return loss, grad


def make_prediction(
    task: Any,
    probs: np.ndarray,
    latency_ms: float,
    meta: dict[str, Any] | None = None,
) -> Prediction:
    """Wrap a legal-support probability vector in a full-pool ``Prediction``."""
    mask = legal_mask_of(task)
    probs = np.where(mask, np.asarray(probs, dtype=np.float64), 0.0)
    total = float(probs.sum())
    if total <= 0.0:
        probs = mask.astype(np.float64)
        total = float(probs.sum())
    probs = probs / total
    # Provenance follows the benchmark, not a hard-coded V1 constant: a lagged
    # / asof_full task carries as-of rates and must not be stamped as leaky.
    mode = str(getattr(task, "meta", {}).get("meta_rate_mode", "full_corpus"))
    full_meta: dict[str, Any] = {
        "meta_rate_mode": mode,
        "meta_rate_asof_leak": mode not in ("lagged", "asof_full"),
    }
    if meta:
        full_meta.update(meta)
    return from_prob_vector(
        probs,
        hero_ids_of(task),
        mask,
        latency_ms=latency_ms,
        candidate_policy="full_legal_pool",
        meta=full_meta,
    )


class NpzPolicyMixin:
    """``save``/``load`` via ``numpy.savez`` for small numpy-only models."""

    def _state_dict(self) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def _restore_state(self, state: dict[str, np.ndarray]) -> None:
        raise NotImplementedError

    def save(self, path: str | Path) -> Path:
        """Persist fitted parameters to ``path`` (exact path, no extension add)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as handle:
            np.savez(handle, **self._state_dict())
        return target

    def load(self, path: str | Path) -> "NpzPolicyMixin":
        """Restore fitted parameters from ``path``."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(target)
        with np.load(target, allow_pickle=False) as data:
            state = {key: data[key] for key in data.files}
        self._restore_state(state)
        return self
