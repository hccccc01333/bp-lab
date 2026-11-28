"""P1 imitation / sequence algorithms for the unified KPL BP benchmark.

Scope
-----
This module registers three small, CPU-only imitation scorers:

* ``listnet_hero_id``       -- ListNet (top-one probability) *listwise* CE,
                               learned hero-ID embeddings + conditional context;
* ``masked_bc``             -- the *controlled* pointwise-CE baseline: identical
                               data, features, architecture, seed and schedule as
                               ``listnet_hero_id``; **the loss is the only difference**;
* ``behavior_transformer``  -- small hierarchical "multi-mode" imitation: a
                               mixture over ``K`` learned hero prototypes followed
                               by a prototype-conditioned refinement head.

Design constraints honoured here
--------------------------------
* Scorer signature ``(task, ctx) -> np.ndarray``; every output goes through
  :func:`kplbp.bench.algorithms.legal_probs` (zero illegal mass, positive legal
  mass summing to one).
* All training assets come from ``ctx.builder`` (``games`` via
  ``builder.build`` and the date-indexed ``frequency_cube`` through
  ``ctx.window_counts``). Nothing is read from other project assets and no
  model file is written.
* A single model is fitted lazily, cached on ``ctx`` and reused across tasks.
  Its training rows are restricted to dates ``<= as_of_date - 2 days`` (the
  benchmark's 91m snapshot-lag policy) *and* strictly before ``ctx.train_cutoff``.
  If an earlier-dated task arrives later, a tighter-cutoff model is refitted so
  the lag invariant always holds.
* Determinism: fixed NumPy generator for row sampling, ``torch.manual_seed``
  before every model construction, no CUDA, no DataLoader workers.

Integration note (deliberately NOT done here)
---------------------------------------------
The registry only contains these algorithms *after this module is imported*.
The runner imports ``kplbp.bench.algorithms`` but does not auto-import sibling
modules.  One line in the runner (or in ``algorithms.py``) is required::

    import kplbp.bench.algo_imitation  # noqa: F401  -- registers P1 scorers

That edit is outside this file's write scope; see docs/bench_p1_imitation.md.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kplbp.bench.algorithms import AlgorithmContext, legal_probs, register
from kplbp.bench.tasks import DecisionTask, TaskSpec, lagged_snapshot_date

# ---------------------------------------------------------------------------
# hyperparameters (kept identical for listnet_hero_id and masked_bc)
# ---------------------------------------------------------------------------

#: Train games are always drawn from the benchmark train window (< 2026-09-01).
TRAIN_WINDOW_END = "2026-09-01"
#: Default cap on *games* used for label reconstruction (keeps build CPU-light).
MAX_TRAIN_GAMES = 800
#: Default cap on reconstructed decisions after the build (keeps fit CPU-light).
MAX_TRAIN_TASKS = 6000
EPOCHS = 24
BATCH_SIZE = 256
LEARNING_RATE = 5e-3
WEIGHT_DECAY = 1e-5
EMBED_DIM = 16
HIDDEN_DIM = 32
#: Auxiliary prototype-mixture weight for behavior_transformer.
PROTO_AUX_WEIGHT = 0.5
#: Permitted prototype counts for behavior_transformer.
VALID_K = (2, 4, 8)
DEFAULT_K = 4
#: Number of conditioning scalars appended to the 16 observation globals.
N_EXTRA_CONTEXT = 2  # log1p(trailing pick volume), log1p(trailing ban volume)

_CACHE_ATTR = "_p1_imitation_cache"


# ---------------------------------------------------------------------------
# small torch models
# ---------------------------------------------------------------------------


class _HeroIdConditional(nn.Module):
    """Learned hero-ID embedding + small conditional MLP -> one logit per hero.

    Deliberately NO handcrafted per-hero features (no table meta rates, no role
    one-hot).  The hero is represented only by its learned ID embedding; all
    hand-crafted information is *contextual* (draft state + trailing volume).
    The two controlled algorithms share this class verbatim.
    """

    def __init__(self, n_heroes: int, context_dim: int) -> None:
        super().__init__()
        self.hero_embedding = nn.Embedding(n_heroes, EMBED_DIM)
        self.mlp = nn.Sequential(
            nn.Linear(EMBED_DIM + context_dim, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, 1),
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (batch, n_heroes)."""
        emb = self.hero_embedding.weight  # (H, d) -- shared for every context
        b = context.shape[0]
        h = emb.unsqueeze(0).expand(b, -1, -1)
        c = context.unsqueeze(1).expand(-1, emb.shape[0], -1)
        return self.mlp(torch.cat((h, c), dim=-1)).squeeze(-1)


class _BehaviorTransformer(nn.Module):
    """Two-stage hierarchical imitation; CPU tiny, no attention stack.

    Stage 1 -- ``gate(context)`` produces a mixture over ``K`` learned hero
    prototypes; the prototype-conditional categorical ``log_proto`` is a proper
    multi-mode distribution over the legal heroes.

    Stage 2 -- a straight-through hard prototype selection chooses one mode and
    a small refinement MLP re-scores heroes *within that cluster*.  The final
    logits are ``log_proto + refinement``.
    """

    def __init__(self, n_heroes: int, context_dim: int, k: int) -> None:
        super().__init__()
        if k not in VALID_K:
            raise ValueError(f"k must be one of {VALID_K}, got {k}")
        self.k = int(k)
        self.hero_embedding = nn.Embedding(n_heroes, EMBED_DIM)
        self.prototypes = nn.Parameter(torch.randn(k, EMBED_DIM) * 0.1)
        self.gate = nn.Sequential(
            nn.Linear(context_dim, HIDDEN_DIM), nn.Tanh(), nn.Linear(HIDDEN_DIM, k),
        )
        self.refine = nn.Sequential(
            nn.Linear(EMBED_DIM * 2 + context_dim, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, 1),
        )

    def forward(self, context: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(final_logits, prototype_mixture_log_probs)``."""
        emb = self.hero_embedding.weight  # (H, d)
        n_h = emb.shape[0]
        b = context.shape[0]
        pi = F.softmax(self.gate(context), dim=-1)  # (B, K)

        # Stage 1: mixture of prototype-conditional legal categoricals.
        affinity = (emb @ self.prototypes.T) / math.sqrt(EMBED_DIM)  # (H, K)
        cluster_logp = F.log_softmax(
            affinity.unsqueeze(0).expand(b, -1, -1).masked_fill(~mask.unsqueeze(-1), -1e4),
            dim=1,
        )  # (B, H, K) -- legal support per mode
        log_proto = torch.logsumexp(cluster_logp + pi.log().unsqueeze(1), dim=-1)  # (B, H)

        # Stage 2: choose one mode (straight-through), refine within it.
        hard = F.one_hot(pi.argmax(dim=-1), num_classes=self.k).to(pi.dtype)
        pi_st = pi + (hard - pi).detach()
        mode_vec = pi_st @ self.prototypes  # (B, d)
        z = torch.cat(
            (
                emb.unsqueeze(0).expand(b, -1, -1),
                mode_vec.unsqueeze(1).expand(-1, n_h, -1),
                context.unsqueeze(1).expand(-1, n_h, -1),
            ),
            dim=-1,
        )
        refinement = self.refine(z).squeeze(-1)  # (B, H)
        return log_proto + refinement, log_proto


# ---------------------------------------------------------------------------
# data / feature construction
# ---------------------------------------------------------------------------


@dataclass
class _TrainArrays:
    contexts: torch.Tensor  # (N, C) float32
    experts: torch.Tensor  # (N,) int64  -- position in the hero action space
    masks: torch.Tensor  # (N, H) bool
    n_tasks: int
    cutoff: str
    build_seconds: float
    n_games: int


def _cache(ctx: AlgorithmContext) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Lazily attach a private cache to the shared context (no file writes)."""
    store = getattr(ctx, _CACHE_ATTR, None)
    if store is None:
        store = {}
        setattr(ctx, _CACHE_ATTR, store)
    return store


def _seed_of(ctx: AlgorithmContext, task: DecisionTask) -> int:
    value = getattr(ctx, "p1_seed", None)
    if value is None:
        value = getattr(task.spec, "seed", 42)
    return int(value)


def _k_of(ctx: AlgorithmContext) -> int:
    value = getattr(ctx, "p1_behavior_k", DEFAULT_K)
    k = int(value)
    if k not in VALID_K:
        raise ValueError(f"p1_behavior_k must be one of {VALID_K}, got {k}")
    return k


def _phase_volumes(ctx: AlgorithmContext, cutoff: str) -> np.ndarray:
    """Leak-free log trailing volume from ctx.builder.frequency_cube.

    ``window_counts`` sums the cumulative cube strictly before ``cutoff``; the
    result is one scalar per phase, i.e. it is *contextual*, not a per-hero
    handcrafted feature, and it contains no rows at/after the decision date.
    """
    if ctx.builder is None:
        return np.zeros(N_EXTRA_CONTEXT, dtype=np.float32)
    out = []
    for phase in ("pick", "ban"):
        counts = ctx.window_counts(cutoff, phase)
        out.append(float(np.log1p(max(0.0, float(np.sum(counts))))))
    return np.asarray(out, dtype=np.float32)


def _context_for(task: DecisionTask, volumes: np.ndarray) -> np.ndarray:
    """The shared conditional feature vector (16 globals + 2 volume scalars)."""
    obs = task.observation()
    globals_ = np.asarray(obs.global_features, dtype=np.float32).ravel()
    if globals_.shape[0] != 16 or volumes.shape[0] != N_EXTRA_CONTEXT:
        raise ValueError("unexpected conditional feature width")
    return np.concatenate((globals_, volumes)).astype(np.float32, copy=False)


def _training_builder(ctx: AlgorithmContext, cutoff: str, seed: int) -> Any:
    """A shallow copy of the real builder whose ``games`` are train-only.

    Copying avoids mutating ``ctx.builder`` (other algorithms share it).  We
    keep whole matches so the global-BP / fearless reconstruction is identical
    to the benchmark's own TaskBuilder.
    """
    assert ctx.builder is not None
    games = ctx.builder.games
    end = min(str(cutoff)[:10], TRAIN_WINDOW_END)
    eligible = games[games["date_str"] < end]
    max_games = int(getattr(ctx, "p1_max_train_games", MAX_TRAIN_GAMES))
    if max_games > 0 and len(eligible) > max_games:
        match_ids = np.asarray(sorted(eligible["match_id"].astype(str).unique()))
        rng = np.random.default_rng(seed ^ 0x5EED)
        n_pick = min(len(match_ids), max(1, max_games // 4))
        chosen = set(str(x) for x in match_ids[rng.choice(len(match_ids), n_pick, replace=False)])
        eligible = eligible[eligible["match_id"].astype(str).isin(chosen)]
    shim = copy.copy(ctx.builder)  # shares table / hero_ids / games_path
    shim.games = eligible
    return shim


def _build_train_arrays(ctx: AlgorithmContext, cutoff: str, seed: int) -> _TrainArrays | None:
    t_build = time.perf_counter()
    shim = _training_builder(ctx, cutoff, seed)
    if len(shim.games) == 0:
        return None
    spec = TaskSpec(
        name="p1-imitation-train",
        split="train",
        bo=0,
        ban_count=0,
        seed=seed,
        sample_limit=int(getattr(ctx, "p1_max_train_tasks", MAX_TRAIN_TASKS)),
    )
    built = shim.build(spec)
    if not built.tasks:
        return None
    volumes = _phase_volumes(ctx, cutoff)
    contexts = np.stack([_context_for(t, volumes) for t in built.tasks]).astype(np.float32)
    experts = np.asarray([int(t.expert_index) for t in built.tasks], dtype=np.int64)
    masks = np.stack([np.asarray(t.legal_mask, dtype=bool) for t in built.tasks])
    return _TrainArrays(
        contexts=torch.from_numpy(contexts),
        experts=torch.from_numpy(experts),
        masks=torch.from_numpy(masks),
        n_tasks=len(built.tasks),
        cutoff=str(cutoff)[:10],
        build_seconds=time.perf_counter() - t_build,
        n_games=int(len(shim.games)),
    )


# ---------------------------------------------------------------------------
# losses -- the ONLY difference between the controlled pair
# ---------------------------------------------------------------------------


def _listnet_top_one_loss(logits: torch.Tensor, experts: torch.Tensor,
                          masks: torch.Tensor) -> torch.Tensor:
    """ListNet top-one cross-entropy over the legal action list.

    With a single expert action, the ground-truth top-one distribution is not a
    delta: ``P_y(j) = softmax(y)_j`` with ``y_j = 1`` for the expert and 0 for
    the other legal heroes, i.e. the expert receives ``e / (e + n_legal - 1)``.
    That soft target is what makes this a genuine listwise objective.
    """
    legal = masks.to(dtype=torch.bool)
    label_scores = torch.zeros_like(logits)
    label_scores.scatter_(1, experts.unsqueeze(1), 1.0)
    q = F.softmax(label_scores.masked_fill(~legal, -1e4), dim=1)
    log_p = F.log_softmax(logits.masked_fill(~legal, -1e4), dim=1)
    return -(q * log_p).sum(dim=1).mean()


def _masked_bc_loss(logits: torch.Tensor, experts: torch.Tensor,
                    masks: torch.Tensor) -> torch.Tensor:
    """Action-masked pointwise binary cross-entropy (per-decision mean)."""
    legal = masks.to(dtype=torch.float32)
    targets = torch.zeros_like(logits)
    targets.scatter_(1, experts.unsqueeze(1), 1.0)
    per_hero = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (per_hero * legal).sum(dim=1).div(legal.sum(dim=1).clamp(min=1.0)).mean()


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------


def _fit_model(kind: str, arrays: _TrainArrays, seed: int, k: int) -> tuple[nn.Module, float]:
    """Fit one model. Same seed / data / schedule for 'listnet' and 'masked_bc'."""
    t0 = time.perf_counter()
    rng_state = torch.get_rng_state()
    torch.manual_seed(seed)
    try:
        n_heroes = int(arrays.masks.shape[1])
        context_dim = int(arrays.contexts.shape[1])
        if kind in ("listnet", "masked_bc"):
            model: nn.Module = _HeroIdConditional(n_heroes, context_dim)
        elif kind == "behavior":
            model = _BehaviorTransformer(n_heroes, context_dim, k)
        else:  # pragma: no cover - internal
            raise ValueError(f"unknown model kind {kind!r}")

        optimizer = torch.optim.Adam(
            model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
        )
        n = arrays.n_tasks
        perm_rng = np.random.default_rng(seed ^ 0xA11CE)
        model.train()
        for _ in range(EPOCHS):
            order = perm_rng.permutation(n)
            for start in range(0, n, BATCH_SIZE):
                idx = torch.from_numpy(order[start:start + BATCH_SIZE].astype(np.int64))
                ctx_b = arrays.contexts[idx]
                exp_b = arrays.experts[idx]
                mask_b = arrays.masks[idx]
                if kind == "behavior":
                    logits, log_proto = model(ctx_b, mask_b)  # type: ignore[operator]
                    loss = _listnet_top_one_loss(logits, exp_b, mask_b)
                    loss = loss + PROTO_AUX_WEIGHT * _listnet_top_one_loss(log_proto, exp_b, mask_b)
                else:
                    logits = model(ctx_b)  # type: ignore[operator]
                    loss = (
                        _listnet_top_one_loss(logits, exp_b, mask_b)
                        if kind == "listnet"
                        else _masked_bc_loss(logits, exp_b, mask_b)
                    )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        model.eval()
    finally:
        torch.set_rng_state(rng_state)  # do not disturb other benchmark code
    return model, time.perf_counter() - t0


def _ensure_model(ctx: AlgorithmContext, task: DecisionTask, kind: str,
                  k: int = DEFAULT_K) -> tuple[nn.Module, dict[str, Any]]:
    """Return a leak-free fitted model for this decision, fitting lazily.

    Invariant: every training row has ``date <= as_of_date - 2 days`` and
    ``date < min(ctx.train_cutoff, 2026-09-01)``.  Reusing an older-cutoff model
    is always safe; a newly observed earlier task forces a tighter refit.
    """
    store = _cache(ctx)
    lag_days = max(2, int(getattr(task.spec, "snapshot_lag_days", 2)))
    safe_date = lagged_snapshot_date(task.as_of_date, lag_days)
    cutoff = min(str(ctx.train_cutoff)[:10], safe_date, TRAIN_WINDOW_END)
    key: tuple[Any, ...] = (kind, k) if kind == "behavior" else (kind,)
    entry = store.get(key)
    if entry is not None and entry["cutoff"] <= cutoff:
        return entry["model"], entry["info"]

    seed = _seed_of(ctx, task)
    arrays = None if ctx.builder is None else _build_train_arrays(ctx, cutoff, seed)
    if arrays is None or arrays.n_tasks == 0:
        info = {
            "kind": kind, "k": k, "cutoff": cutoff, "n_train_tasks": 0,
            "n_train_games": 0, "fit_seconds": 0.0, "build_seconds": 0.0,
            "fallback": "no builder / no eligible train rows: leak-free meta prior used",
        }
        entry = {"cutoff": cutoff, "model": None, "info": info}
        store[key] = entry
        return None, info  # type: ignore[return-value]

    model, fit_seconds = _fit_model(kind, arrays, seed, k)
    info = {
        "kind": kind, "k": k, "cutoff": cutoff,
        "n_train_tasks": arrays.n_tasks, "n_train_games": arrays.n_games,
        "build_seconds": round(arrays.build_seconds, 3),
        "fit_seconds": round(fit_seconds, 3),
        "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "n_heroes": int(arrays.masks.shape[1]),
        "context_dim": int(arrays.contexts.shape[1]),
        "loss": {"listnet": "listnet_top_one_ce", "masked_bc": "masked_pointwise_bce",
                 "behavior": "listnet_ce + 0.5*prototype_mixture_ce"}[kind],
    }
    entry = {"cutoff": cutoff, "model": model, "info": info}
    store[key] = entry
    return model, info


def _score(task: DecisionTask, ctx: AlgorithmContext, kind: str,
           k: int = DEFAULT_K) -> np.ndarray:
    model, info = _ensure_model(ctx, task, kind, k)
    if model is None:
        # Synthetic runs / empty training window: a deterministic, leak-free
        # prior fallback.  Deliberately not used on real builder-backed runs.
        base = ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate
        scores = np.log(np.clip(np.asarray(base, dtype=np.float64), 1e-4, 1.0))
        task.meta["p1_imitation_fallback"] = info.get("fallback", "fallback")
    else:
        volumes = _phase_volumes(ctx, info["cutoff"])
        ctx_vec = torch.from_numpy(_context_for(task, volumes)).unsqueeze(0)
        with torch.no_grad():
            if kind == "behavior":
                logits, _ = model(ctx_vec, torch.from_numpy(task.legal_mask[None, :]))
            else:
                logits = model(ctx_vec)
            scores = logits[0].detach().cpu().numpy()
    if kind == "listnet":
        # S6 diagnostic: oracle temperature sweep on the listwise logits.
        # Default 1.0 preserves the P1/P3 behaviour exactly. Selecting T on the
        # evaluation set is NOT deployable; use a train-fitted T in production.
        temp = float(getattr(ctx, "listnet_temperature", 1.0))
        if temp != 1.0:
            scores = scores / max(temp, 1e-3)
            task.meta["listnet_temperature"] = temp
    return legal_probs(scores, task.legal_mask)


# ---------------------------------------------------------------------------
# registered scorers
# ---------------------------------------------------------------------------


@register(
    "listnet_hero_id",
    description=(
        "ListNet top-one listwise CE imitation with learned hero-ID embeddings "
        "and conditional draft context (small CPU torch model)"
    ),
    surrogate=False,
    reused_asset="ctx.builder.games via TaskBuilder.build + ctx.window_counts(frequency_cube)",
    caveats=(
        "NOT the deployed SelectorAssist/v9 selector: no player, relation, 91m or "
        "patch features and no temperature fit. Offline labels are reconstructed "
        "from final pick/ban sets (build_sequence slot order), not human timestamps. "
        "Trained once on rows <= as_of-2d and before the train cutoff; no online "
        "updates. Controlled pair with masked_bc: only the loss differs."
    ),
)
def listnet_hero_id(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _score(task, ctx, "listnet")


@register(
    "masked_bc",
    description=(
        "Action-masked behavioral cloning: pointwise BCE with the SAME features, "
        "architecture, data, seed and schedule as listnet_hero_id (only the loss differs)"
    ),
    surrogate=False,
    reused_asset="ctx.builder.games via TaskBuilder.build + ctx.window_counts(frequency_cube)",
    caveats=(
        "Controlled baseline for listnet_hero_id, not a deploy model. Inference "
        "reuses the harness legal_probs softmax over the sigmoid-trained logits so "
        "the post-processing is identical in both arms. Same offline label "
        "reconstruction and >=2d training lag caveats apply."
    ),
)
def masked_bc(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _score(task, ctx, "masked_bc")


@register(
    "behavior_transformer",
    description=(
        "Small hierarchical imitation: soft mixture over K learned hero prototypes "
        "(K in {2,4,8}, default 4) then prototype-conditioned cluster refinement"
    ),
    surrogate=False,
    reused_asset="ctx.builder.games via TaskBuilder.build + ctx.window_counts(frequency_cube)",
    caveats=(
        "Multi-mode imitation is a research surrogate, NOT the deployed MoE/selector. "
        "K defaults to 4 (override ctx.p1_behavior_k in {2,4,8}); prototype identities "
        "are unidentifiable up to permutation. Two-head objective is a listwise CE plus "
        "a 0.5-weighted prototype-mixture CE. Same offline label reconstruction and "
        ">=2d training-lag caveats; not directly comparable to the controlled pair."
    ),
)
def behavior_transformer(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _score(task, ctx, "behavior", _k_of(ctx))


__all__ = ["listnet_hero_id", "masked_bc", "behavior_transformer"]
