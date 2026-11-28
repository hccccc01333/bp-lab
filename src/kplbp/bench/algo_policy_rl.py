"""P2 masked policy-gradient scorers for the unified KPL BP benchmark.

Registered scorers
------------------
* ``masked_ppo``       -- clipped-surrogate (PPO) policy gradient on a masked
                          categorical policy, random weight initialization;
* ``masked_ppo_bc_warm`` -- the *same* PPO routine and the *same* total number
                          of optimizer updates, with the policy output layer
                          initialized by a closed-form supervised BC fit to
                          logged coach actions.  Initialization is the only
                          difference between the two arms.

Both are **MECHANISM TEST ONLY: proxy reward, no credible value model, no OPE**.
The reward is a transparent function of ``AlgorithmContext.proxy_game_win``
(lineup-strength proxy) and a smoothed empirical likelihood of the logged
coach action (reconstructed from final pick/ban sets).  There is no learned
critic, no credible value model, no OPE estimator, and no claim of any
win-rate improvement.  Top-1 / Top-3 / NLL here are agreement with a
reconstructed offline label, not decision quality.

Contract and reuse
------------------
Scorer signature ``(task, ctx) -> np.ndarray``; every output passes through
:func:`kplbp.bench.algorithms.legal_probs` (zero illegal mass, positive legal
mass summing to one).  Training rows come only from ``ctx.builder.games`` with
``date < min(ctx.train_cutoff, as_of - 2 days, 2026-09-01)`` and at most 6,000
reconstructed decisions.  The feature vector (16 DraftObservation globals +
2 leak-free log-volume scalars) and the network shape (hero-ID embedding 16,
MLP 32) deliberately match the P1 ``masked_bc`` controlled pair so that
``masked_bc`` can be used as the existing supervised anchor; that scorer is
NOT reimplemented or modified here.  CPU torch only, fixed seed, ambient RNG
state and thread count restored after every fit.  No files are written.

Integration note (deliberately NOT done here)
---------------------------------------------
The registry contains these names only after this module is imported.  The
runner does not auto-import sibling modules, so the integrator must add one
line to ``runner.py`` (or ``algorithms.py``)::

    import kplbp.bench.algo_policy_rl  # noqa: F401 -- registers P2 policy scorers

That edit is outside this file's write scope; see docs/bench_p2_policy_rl.md.
"""

from __future__ import annotations

import copy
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
# hyperparameters (hard-coded and shared by BOTH arms of the controlled pair)
# ---------------------------------------------------------------------------

#: Train games are always drawn from the benchmark train window.
TRAIN_WINDOW_END = "2026-09-01"
#: Whole matches sampled for label reconstruction (caps build cost).
MAX_TRAIN_GAMES = 800
#: Hard cap on reconstructed decisions used for fitting.
MAX_TRAIN_TASKS = 6000

#: Context = 16 observation globals + 2 contextual log-volume scalars.
N_EXTRA_CONTEXT = 2
EMBED_DIM = 16
HIDDEN_DIM = 32

#: PPO schedule: 2 collection rounds x 2 epochs x 18 minibatches = 72 updates.
PPO_ROLLOUTS = 2
PPO_EPOCHS = 2
UPDATES_PER_PASS = 18
BATCH_SIZE = 256
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-5
CLIP_EPS = 0.2
ENTROPY_COEF = 0.005

#: Transparent reward shaping.
COACH_REWARD_WEIGHT = 0.25
COACH_SMOOTHING = 20.0
PROXY_CLIP = 4.0
COACH_ADV_CLIP = 3.0
TOTAL_ADV_CLIP = 4.0

#: Closed-form BC warm start (no optimizer steps, so both arms take the
#: identical 72 PPO gradient steps and differ ONLY in initial weights).
BC_INIT_DECISIONS = 800
BC_RIDGE = 1e-3

_CACHE_ATTR = "_p2_policy_cache"
_FALLBACK_FLAG = "p2_policy_fallback"


# ---------------------------------------------------------------------------
# tiny CPU policy network (same shape as the P1 controlled pair)
# ---------------------------------------------------------------------------


class _MaskedPolicy(nn.Module):
    """Learned hero-ID embedding + small conditional MLP -> one logit per hero.

    Deliberately no handcrafted per-hero features: hero identity is a learned
    ID embedding and all information about the draft is conditional context.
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
        emb = self.hero_embedding.weight  # (H, d)
        b = context.shape[0]
        h = emb.unsqueeze(0).expand(b, -1, -1)
        c = context.unsqueeze(1).expand(-1, emb.shape[0], -1)
        return self.mlp(torch.cat((h, c), dim=-1)).squeeze(-1)


def _masked_log_probs(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Log-softmax restricted to the legal subset (illegal logits -> -1e4)."""
    return F.log_softmax(logits.masked_fill(~mask, -1e4), dim=1)


# ---------------------------------------------------------------------------
# data / feature construction (leak-free, builder-backed)
# ---------------------------------------------------------------------------


@dataclass
class _TrainArrays:
    contexts: torch.Tensor       # (N, C) float32
    experts: torch.Tensor        # (N,) int64 -- logged coach action index
    masks: torch.Tensor          # (N, H) bool
    advantages: torch.Tensor     # (N, H) float32, transparent proxy advantage
    coach_logp: torch.Tensor     # (N, H) float32, centred log coach likelihood
    n_tasks: int
    cutoff: str
    build_seconds: float
    n_games: int


def _cache(ctx: AlgorithmContext) -> dict[tuple[Any, ...], dict[str, Any]]:
    store = getattr(ctx, _CACHE_ATTR, None)
    if store is None:
        store: dict[tuple[Any, ...], dict[str, Any]] = {}
        setattr(ctx, _CACHE_ATTR, store)
    return store


def _seed_of(ctx: AlgorithmContext, task: DecisionTask) -> int:
    value = getattr(ctx, "p2_seed", None)
    return int(value if value is not None else getattr(task.spec, "seed", 42))


def _phase_volumes(ctx: AlgorithmContext, cutoff: str) -> np.ndarray:
    """Two leak-free context scalars from the cumulative frequency cube.

    ``window_counts`` sums strictly before ``cutoff``; the scalars are
    contextual (one per phase), never per-hero handcrafted features.
    """
    if ctx.builder is None:
        return np.zeros(N_EXTRA_CONTEXT, dtype=np.float32)
    out = []
    for phase in ("pick", "ban"):
        counts = ctx.window_counts(cutoff, phase)
        out.append(float(np.log1p(max(0.0, float(np.sum(counts))))))
    return np.asarray(out, dtype=np.float32)


def _context_for(task: DecisionTask, volumes: np.ndarray) -> np.ndarray:
    obs = task.observation()
    globals_ = np.asarray(obs.global_features, dtype=np.float32).ravel()
    if globals_.shape[0] != 16 or volumes.shape[0] != N_EXTRA_CONTEXT:
        raise ValueError("unexpected conditional feature width")
    return np.concatenate((globals_, volumes)).astype(np.float32, copy=False)


def _training_builder(ctx: AlgorithmContext, cutoff: str, seed: int) -> Any:
    """Shallow copy of the builder whose ``games`` are train-only.

    Whole matches are kept, so global-BP / fearless reconstruction is exactly
    the benchmark's own ``TaskBuilder.build``.  The shared builder is untouched.
    """
    assert ctx.builder is not None
    games = ctx.builder.games
    end = min(str(cutoff)[:10], TRAIN_WINDOW_END)
    eligible = games[games["date_str"] < end]
    max_games = int(getattr(ctx, "p2_max_train_games", MAX_TRAIN_GAMES))
    if max_games > 0 and len(eligible) > max_games:
        match_ids = np.asarray(sorted(eligible["match_id"].astype(str).unique()))
        rng = np.random.default_rng(seed ^ 0x5EED)
        n_pick = min(len(match_ids), max(1, max_games // 4))
        chosen = set(str(x) for x in match_ids[rng.choice(len(match_ids), n_pick, replace=False)])
        eligible = eligible[eligible["match_id"].astype(str).isin(chosen)]
    shim = copy.copy(ctx.builder)
    shim.games = eligible
    return shim


def _bucket(task: DecisionTask) -> tuple[int, int, int]:
    ph = 0 if task.phase == "ban" else 1
    side = 0 if task.side == "blue" else 1
    gb = min(7, max(1, int(task.game_index))) - 1
    return ph, side, gb


def _proxy_values(ctx: AlgorithmContext, task: DecisionTask) -> np.ndarray:
    """Transparent proxy payoff for *every* legal action (0 on illegal ones).

    * pick: p(blue wins) after adding the hero to the acting side, via
      ``ctx.proxy_game_win`` (mean meta-pick-rate strength difference);
    * ban: denial, i.e. p_without - p_with when the opponent would receive the
      hero.  Both are the project's documented proxy, not a trained value model.
    """
    raw = np.zeros(ctx.n_heroes, dtype=np.float64)
    legal = np.flatnonzero(task.legal_mask)
    if legal.size == 0:
        return raw
    state = task.state
    own = [int(h) for h in state.picks(task.side)]
    opp_side = "red" if task.side == "blue" else "blue"
    opp = [int(h) for h in state.picks(opp_side)]
    score_diff = float(getattr(state, "series_score_blue", 0) or 0) - float(
        getattr(state, "series_score_red", 0) or 0
    )
    # One direct call anchors the payoff to the harness proxy; the per-hero
    # values use its identical closed form (mean meta-pick-rate strength, 3x
    # strength difference + 0.08*score_diff, logistic) vectorised over the
    # legal set so fitting 6k decisions stays cheap.
    baseline = ctx.proxy_game_win(own, opp, task.side, score_diff)
    meta = np.asarray(ctx.table.meta_pick_rate, dtype=np.float64)
    pos = {int(hid): i for i, hid in enumerate(ctx.hero_ids)}
    own_idx = [pos[hid] for hid in own if hid in pos]
    opp_idx = [pos[hid] for hid in opp if hid in pos]
    own_sum = float(meta[own_idx].sum()) if own_idx else 0.0
    opp_sum = float(meta[opp_idx].sum()) if opp_idx else 0.0
    own_mean = float(meta[own_idx].mean()) if own_idx else 0.35
    opp_mean = float(meta[opp_idx].mean()) if opp_idx else 0.35
    hero_meta = meta[[pos[int(ctx.hero_ids[i])] for i in legal]]

    def p_with_hero(add_sum: float, add_n: int, other_mean: float,
                    add_to_blue: bool) -> np.ndarray:
        plus = (add_sum + hero_meta) / (add_n + 1) if add_n > 0 else hero_meta
        strength_diff = 3.0 * (plus - other_mean)
        if not add_to_blue:
            strength_diff = -strength_diff
        diff = strength_diff + 0.08 * score_diff
        return 1.0 / (1.0 + np.exp(-np.clip(diff, -60.0, 60.0)))

    if task.phase == "pick":
        raw[legal] = p_with_hero(own_sum, len(own_idx), opp_mean, task.side == "blue")
    else:
        # Ban denial: how much the opponent's proxy improves if they take it.
        raw[legal] = baseline - p_with_hero(
            opp_sum, len(opp_idx), own_mean, task.side == "red"
        )
    return np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)


def _build_train_arrays(ctx: AlgorithmContext, cutoff: str, seed: int) -> _TrainArrays | None:
    t_build = time.perf_counter()
    shim = _training_builder(ctx, cutoff, seed)
    if len(shim.games) == 0:
        return None
    spec = TaskSpec(
        name="p2-masked-ppo-train",
        split="train",
        bo=0,
        ban_count=0,
        seed=seed,
        sample_limit=int(getattr(ctx, "p2_max_train_tasks", MAX_TRAIN_TASKS)),
    )
    built = shim.build(spec)
    if not built.tasks:
        return None

    n = len(built.tasks)
    h = ctx.n_heroes
    volumes = _phase_volumes(ctx, cutoff)
    contexts = np.stack([_context_for(t, volumes) for t in built.tasks]).astype(np.float32)
    experts = np.asarray([int(t.expert_index) for t in built.tasks], dtype=np.int64)
    masks = np.stack([np.asarray(t.legal_mask, dtype=bool) for t in built.tasks])

    # Smoothed empirical coach-action likelihood, keyed by (phase, side, game).
    counts = np.zeros((2, 2, 8, h), dtype=np.float64)
    for t in built.tasks:
        ph, side, gb = _bucket(t)
        counts[ph, side, gb, t.expert_index] += 1.0

    raw = np.zeros((n, h), dtype=np.float64)
    coach_logp = np.zeros((n, h), dtype=np.float32)
    for k, t in enumerate(built.tasks):
        ph, side, gb = _bucket(t)
        base = ctx.table.meta_ban_rate if ph == 0 else ctx.table.meta_pick_rate
        prior = np.clip(np.asarray(base, dtype=np.float64), 1e-4, 1.0)
        q = counts[ph, side, gb] + COACH_SMOOTHING * prior
        q = q / max(float(q.sum()), 1e-12)
        logq = np.log(np.clip(q, 1e-9, 1.0))
        legal = np.flatnonzero(masks[k])
        if legal.size:
            centred = logq[legal] - float(logq[legal].mean())
            coach_logp[k, legal] = np.clip(centred, -COACH_ADV_CLIP, COACH_ADV_CLIP).astype(np.float32)
            raw[k, legal] = _proxy_values(ctx, t)[legal]

    # Normalise the proxy scale once over all legal entries (no learned critic).
    legal_vals = raw[masks]
    scale = float(np.clip(1.0 / (float(np.std(legal_vals)) + 1e-6), 1.0, 50.0)) if legal_vals.size else 1.0
    row_mean = raw.sum(axis=1) / np.maximum(masks.sum(axis=1), 1)
    proxy_adv = np.clip((raw - row_mean[:, None]) * scale, -PROXY_CLIP, PROXY_CLIP)
    advantages = np.clip(
        proxy_adv + COACH_REWARD_WEIGHT * coach_logp.astype(np.float64),
        -TOTAL_ADV_CLIP, TOTAL_ADV_CLIP,
    ) * masks

    return _TrainArrays(
        contexts=torch.from_numpy(contexts),
        experts=torch.from_numpy(experts),
        masks=torch.from_numpy(masks),
        advantages=torch.from_numpy(advantages.astype(np.float32)),
        coach_logp=torch.from_numpy(coach_logp),
        n_tasks=n,
        cutoff=str(cutoff)[:10],
        build_seconds=time.perf_counter() - t_build,
        n_games=int(len(shim.games)),
    )


# ---------------------------------------------------------------------------
# supervised BC initialization (closed form: zero optimizer steps)
# ---------------------------------------------------------------------------


def _warm_start(model: _MaskedPolicy, arrays: _TrainArrays, seed: int) -> int:
    """Closed-form BC warm start of ``model.mlp[-1]``; returns fitted pair count.

    Ridge-fit the policy's output layer to the smoothed log likelihood of the
    logged coach action, conditional on the same 18-d context.  This is a
    supervised behavioural-cloning fit that consumes **no optimizer steps**, so
    both arms run exactly the same PPO updates and initialization is the only
    difference between them.
    """
    rng = np.random.default_rng(seed ^ 0xB1C0)
    n = min(arrays.n_tasks, BC_INIT_DECISIONS)
    idx = np.sort(rng.choice(arrays.n_tasks, size=n, replace=False)) if n < arrays.n_tasks else np.arange(n)
    z_chunks: list[torch.Tensor] = []
    y_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        emb = model.hero_embedding.weight
        body = model.mlp[:2]  # Linear -> Tanh, kept frozen during the BC fit
        contexts = arrays.contexts
        masks = arrays.masks
        targets = arrays.coach_logp
        for row in idx:
            r = int(row)
            legal = torch.nonzero(masks[r]).flatten()
            if legal.numel() == 0:
                continue
            c = contexts[r].unsqueeze(0).expand(legal.numel(), -1)
            z = body(torch.cat((emb[legal], c), dim=-1))
            z_chunks.append(z.double())
            y_chunks.append(targets[r, legal].double())
    if not z_chunks:
        return 0
    z_mat = torch.cat(z_chunks, dim=0)
    y_vec = torch.cat(y_chunks, dim=0)
    n_pairs = int(z_mat.shape[0])
    z_aug = torch.cat((z_mat, torch.ones(z_mat.shape[0], 1, dtype=z_mat.dtype)), dim=1)
    gram = z_aug.T @ z_aug + BC_RIDGE * torch.eye(z_aug.shape[1], dtype=z_mat.dtype)
    rhs = z_aug.T @ y_vec
    solution = torch.linalg.solve(gram, rhs)
    with torch.no_grad():
        model.mlp[2].weight.copy_(solution[:-1].to(torch.float32).unsqueeze(0))
        model.mlp[2].bias.copy_(solution[-1:].to(torch.float32))
    return n_pairs


# ---------------------------------------------------------------------------
# PPO fit -- identical for both arms
# ---------------------------------------------------------------------------


def _fit_policy(arrays: _TrainArrays, seed: int, bc_warm: bool) -> tuple[nn.Module, dict[str, Any]]:
    t0 = time.perf_counter()
    rng_state = torch.get_rng_state()
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    try:
        model = _MaskedPolicy(int(arrays.masks.shape[1]), int(arrays.contexts.shape[1]))
        n_pairs = _warm_start(model, arrays, seed) if bc_warm else 0
        optimizer = torch.optim.Adam(
            model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
        )
        mb_rng = np.random.default_rng(seed ^ 0x9E37)
        n = arrays.n_tasks
        batch = min(BATCH_SIZE, n)
        updates = 0
        model.train()
        for _ in range(PPO_ROLLOUTS):
            with torch.no_grad():
                logits = model(arrays.contexts)
                logp = _masked_log_probs(logits, arrays.masks)
                probs = logp.exp()
                actions = torch.multinomial(probs, 1)              # on-policy sample
                old_logp = logp.gather(1, actions).squeeze(1)       # same mask
                advantage = arrays.advantages.gather(1, actions).squeeze(1)
            for _ in range(PPO_EPOCHS):
                for _ in range(UPDATES_PER_PASS):
                    idx = torch.from_numpy(
                        mb_rng.choice(n, size=batch, replace=(batch < n)).astype(np.int64)
                    )
                    ctx_b = arrays.contexts[idx]
                    mask_b = arrays.masks[idx]
                    logp_new = _masked_log_probs(model(ctx_b), mask_b)
                    new_logp = logp_new.gather(1, actions[idx]).squeeze(1)
                    ratio = torch.exp(new_logp - old_logp[idx])
                    adv = advantage[idx]
                    surrogate = torch.min(
                        ratio * adv,
                        torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv,
                    )
                    with torch.no_grad():
                        prob_b = logp_new.exp()
                    entropy = -(prob_b * logp_new).sum(dim=1)
                    loss = -surrogate.mean() - ENTROPY_COEF * entropy.mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    updates += 1
        model.eval()
    finally:
        torch.set_rng_state(rng_state)
        torch.set_num_threads(n_threads)
    info = {
        "kind": "masked_ppo_bc_warm" if bc_warm else "masked_ppo",
        "init": "closed_form_bc_output_layer" if bc_warm else "torch_default_random",
        "bc_fit_pairs": n_pairs,
        "ppo_updates": updates,
        "total_optimizer_updates": updates,  # BC init consumes zero optimizer steps
        "rollouts": PPO_ROLLOUTS,
        "epochs": PPO_EPOCHS,
        "updates_per_pass": UPDATES_PER_PASS,
        "clip_eps": CLIP_EPS,
        "entropy_coef": ENTROPY_COEF,
        "fit_seconds": round(time.perf_counter() - t0, 3),
    }
    return model, info


# ---------------------------------------------------------------------------
# lazy cache + scorer
# ---------------------------------------------------------------------------


def _ensure_model(
    ctx: AlgorithmContext, task: DecisionTask, kind: str,
) -> tuple[nn.Module | None, dict[str, Any]]:
    store = _cache(ctx)
    lag_days = max(2, int(getattr(task.spec, "snapshot_lag_days", 2)))
    safe_date = lagged_snapshot_date(task.as_of_date, lag_days)
    cutoff = min(str(ctx.train_cutoff)[:10], safe_date, TRAIN_WINDOW_END)
    key = (kind, cutoff)
    entry = store.get(key)
    if entry is not None:
        return entry["model"], entry["info"]

    seed = _seed_of(ctx, task)
    arrays = store.get(("arrays", cutoff))
    if arrays is None and ctx.builder is not None:
        arrays = _build_train_arrays(ctx, cutoff, seed)
        store[("arrays", cutoff)] = arrays
    if arrays is None or arrays.n_tasks == 0:
        info = {
            "kind": kind, "cutoff": cutoff, "n_train_tasks": 0,
            "fallback": "no builder / no eligible train rows: leak-free meta prior used",
        }
        store[key] = {"model": None, "info": info}
        return None, info

    model, fit_info = _fit_policy(arrays, seed, bc_warm=(kind == "masked_ppo_bc_warm"))
    info = {
        **fit_info,
        "cutoff": cutoff,
        "n_train_tasks": arrays.n_tasks,
        "n_train_games": arrays.n_games,
        "build_seconds": round(arrays.build_seconds, 3),
        "n_heroes": int(arrays.masks.shape[1]),
        "context_dim": int(arrays.contexts.shape[1]),
        "reward": "proxy_game_win advantage + 0.25 * centred log coach-action likelihood",
    }
    store[key] = {"model": model, "info": info}
    return model, info


def _score(task: DecisionTask, ctx: AlgorithmContext, kind: str) -> np.ndarray:
    model, info = _ensure_model(ctx, task, kind)
    if model is None:
        base = ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate
        scores = np.log(np.clip(np.asarray(base, dtype=np.float64), 1e-4, 1.0))
        task.meta[_FALLBACK_FLAG] = info.get("fallback", "fallback")
    else:
        volumes = _phase_volumes(ctx, info["cutoff"])
        ctx_vec = torch.from_numpy(_context_for(task, volumes)).unsqueeze(0)
        # A batch of one with ~133 heroes is far faster with one torch thread;
        # the default multi-thread dispatch costs tens of milliseconds here.
        threads = torch.get_num_threads()
        if threads != 1:
            torch.set_num_threads(1)
        try:
            with torch.no_grad():
                scores = model(ctx_vec)[0].detach().cpu().numpy()
        finally:
            if threads != 1:
                torch.set_num_threads(threads)
    task_meta_key = f"p2_{kind}_fit"
    if task_meta_key not in task.meta:
        task.meta[task_meta_key] = {
            k: info[k] for k in (
                "cutoff", "n_train_tasks", "n_train_games", "build_seconds",
                "fit_seconds", "total_optimizer_updates", "init", "reward",
            ) if k in info
        }
    return legal_probs(scores, task.legal_mask)


# ---------------------------------------------------------------------------
# registered scorers
# ---------------------------------------------------------------------------

_CAVEAT = (
    "MECHANISM TEST ONLY: proxy reward, no credible value model, no OPE. "
    "Reward = ctx.proxy_game_win lineup-strength advantage + 0.25 * centred log "
    "empirical likelihood of the logged coach action; both terms are transparent "
    "proxies, not real win labels. Offline labels are reconstructed from final "
    "pick/ban sets (build_sequence slot order), not human timestamps. "
    "Top-1/Top-3/NLL measure agreement with that reconstructed label, NOT decision "
    "quality; no win-rate improvement is claimed. Small CPU MLP, 72 PPO updates, "
    "no learned critic, no self-play/league."
)


@register(
    "masked_ppo",
    description=(
        "Masked categorical PPO (clipped surrogate, legal-renormalised softmax, "
        "small CPU torch MLP) trained on transparent proxy rewards; random init"
    ),
    surrogate=True,
    reused_asset="ctx.builder.games via TaskBuilder.build + ctx.window_counts(frequency_cube); ctx.proxy_game_win",
    caveats=_CAVEAT,
)
def masked_ppo(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _score(task, ctx, "masked_ppo")


@register(
    "masked_ppo_bc_warm",
    description=(
        "Same masked PPO, same data/seed/feature/network and same 72-update budget; "
        "policy initialized by a closed-form supervised BC fit to logged coach actions"
    ),
    surrogate=True,
    reused_asset="ctx.builder.games via TaskBuilder.build + ctx.window_counts(frequency_cube); ctx.proxy_game_win",
    caveats=_CAVEAT + (
        " Controlled pair with masked_ppo: initialization (BC output-layer fit vs "
        "random) is the only difference; both arms take exactly the same PPO updates. "
        "masked_bc (P1) is the untouched supervised anchor."
    ),
)
def masked_ppo_bc_warm(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _score(task, ctx, "masked_ppo_bc_warm")


__all__ = ["masked_ppo", "masked_ppo_bc_warm"]
