"""P2 discrete offline-RL mechanism-test scorers for the unified KPL BP benchmark.

Scope
-----
This module registers three small, CPU-only *discrete* offline-RL scorers:

* ``discrete_iql``      -- expectile (tau=0.7) value/Q regression + advantage-
                           weighted (AWR) behaviour cloning;
* ``discrete_cql``      -- ``discrete_iql`` **plus** the discrete CQL
                           logsumexp conservatism penalty on Q;
* ``td3_bc_discrete``   -- Q-gradient policy update plus a lambda*BC term.

All three are deliberately **MECHANISM TESTS**.  The offline reward is a
*transparent proxy* computed from :meth:`AlgorithmContext.proxy_game_win`
(meta-rate lineup win proxy), not a trained/credible value model and not an
off-policy-evaluated return.  Every scorer is registered with ``surrogate=True``
and the verbatim caveat required by ``docs/prereg_p2_offline_policy.md`` §4.
No Top-k / NLL number produced by these scorers is a win-rate claim.

Controlled design
-----------------
The three scorers share **one** data pipeline, **one** feature vector, **one**
network class, **one** seed and **one** optimizer budget.  A single
``_fit_bundle(kind, ...)`` function branches only at the loss terms, so:

* IQL vs CQL differs *only* by the CQL regularizer (identical V head, identical
  Q backup, identical AWR policy head) -- this isolates the regularizer;
* IQL vs TD3+BC differs only in the policy objective (AWR-weighted BC vs
  ``-E_pi[Q] + lambda*BC``) with the same Q/V networks and backup;
* all three vs the existing ``masked_bc`` scorer share the same 18-d conditional
  context, the same hero-ID embedding/MLP architecture, the same train-only,
  lag-safe rows and the same inference post-processing.  ``masked_bc`` is *not*
  reimplemented or modified here; it is used only as the supervised anchor for
  an explicit comparison (see ``docs/bench_p2_offline_rl.md``).

Integration note (deliberately NOT done here; write scope is two files only)
----------------------------------------------------------------------------
The registry contains these names only *after this module is imported*.  The
runner imports ``kplbp.bench.algorithms`` but does not auto-import sibling
modules.  One line in ``runner.py`` (or ``algorithms.py``) is required::

    import kplbp.bench.algo_offline_rl  # noqa: F401  -- registers P2 scorers

That edit is outside this file's write scope; see docs/bench_p2_offline_rl.md.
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
# hyperparameters -- identical for all three algorithms (controlled pair)
# ---------------------------------------------------------------------------

#: Hard upper bound on the training split (P2 prereg §2).  Combined with the
#: per-decision as-of lag this is the effective end of the training window.
TRAIN_WINDOW_END = "2026-09-01"
#: Whole matches sampled for label reconstruction (keeps the build CPU-light).
MAX_TRAIN_GAMES = 320
#: Cap on reconstructed decisions; whole games are kept so trajectories stay
#: intact (a random row sample would break the s -> s' transition).
MAX_TRAIN_DECISIONS = 6000
EPOCHS = 20
BATCH_SIZE = 256
LEARNING_RATE = 5e-3
WEIGHT_DECAY = 1e-5
EMBED_DIM = 16
HIDDEN_DIM = 32
#: 16 DraftObservation globals + 2 leak-free trailing-volume scalars.
N_EXTRA_CONTEXT = 2
N_CONTEXT = 16 + N_EXTRA_CONTEXT

# objective constants (fixed, not tuned on the test split)
GAMMA = 0.5                 # discounted one-step proxy-reward backup
TAU = 0.7                   # IQL expectile
AWR_BETA = 1.0              # AWR temperature in exp(advantage / beta)
ADV_CLIP = 10.0             # numeric guard on exp weights
CQL_ALPHA = 1.0             # discrete-CQL conservative penalty weight
TD3BC_LAMBDA = 1.0          # BC weight in the TD3+BC-style policy loss
REWARD_SCALE = 10.0         # scaling of the transparent proxy reward
V_LOSS_WEIGHT = 0.5         # weight of the value-head loss in the joint update
TARGET_CLIP = 20.0          # clamp on r + gamma*V(s')

_CACHE_ATTR = "_p2_offline_rl_cache"
KINDS = ("iql", "cql", "td3_bc")

_SURROGATE_CAVEAT = "MECHANISM TEST ONLY: proxy reward, no credible value model, no OPE"

_REUSED = "ctx.builder.games via TaskBuilder.build + ctx.window_counts(frequency_cube) + ctx.proxy_game_win"


# ---------------------------------------------------------------------------
# shared small torch-CPU networks (same class for Q and policy heads)
# ---------------------------------------------------------------------------


class _HeroScoreNet(nn.Module):
    """Learned hero-ID embedding + conditional MLP -> one scalar per hero.

    Verbatim the P1 ``_HeroIdConditional`` architecture (Embedding(H,16),
    Linear(34,32)-Tanh-Linear(32,1)) so the network capacity is directly
    comparable with ``masked_bc``.  Used for Q(s,.) and for policy logits.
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
        return self.mlp(torch.cat((h, c), dim=-1)).squeeze(-1)  # (B, H)


class _StateValueNet(nn.Module):
    """Tiny state-value head V(s); identical for all three algorithms."""

    def __init__(self, context_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(context_dim, HIDDEN_DIM), nn.Tanh(), nn.Linear(HIDDEN_DIM, 1),
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        return self.mlp(context).squeeze(-1)  # (B,)


@dataclass
class _Bundle:
    q_net: _HeroScoreNet
    v_net: _StateValueNet
    policy_net: _HeroScoreNet
    info: dict[str, Any]


@dataclass
class _RLArrays:
    contexts: torch.Tensor           # (N, C) float32
    actions: torch.Tensor            # (N,) int64
    masks: torch.Tensor              # (N, H) bool
    rewards: torch.Tensor            # (N,) float32 -- transparent proxy
    next_contexts: torch.Tensor      # (N, C) float32
    dones: torch.Tensor              # (N,) float32
    n_tasks: int
    cutoff: str
    build_seconds: float
    n_games: int
    reward_mean: float
    reward_min: float
    reward_max: float


# ---------------------------------------------------------------------------
# cache / configuration helpers
# ---------------------------------------------------------------------------


def _cache(ctx: AlgorithmContext) -> dict[tuple[Any, ...], dict[str, Any]]:
    store = getattr(ctx, _CACHE_ATTR, None)
    if store is None:
        store = {}
        setattr(ctx, _CACHE_ATTR, store)
    return store


def _seed_of(ctx: AlgorithmContext, task: DecisionTask) -> int:
    value = getattr(ctx, "p2_seed", None)
    if value is None:
        value = getattr(task.spec, "seed", 42)
    return int(value)


# ---------------------------------------------------------------------------
# features / data -- numerically identical to algo_imitation.masked_bc except
# that whole games are retained so s -> s' transitions remain valid.
# ---------------------------------------------------------------------------


def _phase_volumes(ctx: AlgorithmContext, cutoff: str) -> np.ndarray:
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
    """Shallow copy of the real builder whose ``games`` are train-only."""
    assert ctx.builder is not None
    games = ctx.builder.games
    end = min(str(cutoff)[:10], TRAIN_WINDOW_END)
    eligible = games[games["date_str"] < end]
    max_games = int(getattr(ctx, "p2_max_train_games", MAX_TRAIN_GAMES))
    if max_games > 0 and len(eligible) > max_games:
        match_ids = np.asarray(sorted(eligible["match_id"].astype(str).unique()))
        rng = np.random.default_rng(seed ^ 0x5EED12)
        n_pick = min(len(match_ids), max_games)
        chosen = set(str(x) for x in match_ids[rng.choice(len(match_ids), n_pick, replace=False)])
        eligible = eligible[eligible["match_id"].astype(str).isin(chosen)]
    shim = copy.copy(ctx.builder)
    shim.games = eligible
    return shim


def _proxy_reward(ctx: AlgorithmContext, task: DecisionTask) -> float:
    """Transparent proxy reward for one reconstructed decision.

    * pick: improvement in ``ctx.proxy_game_win`` after adding the chosen hero
      to the acting side's lineup;
    * ban: reduction in the opponent's proxy after *they* would take the hero
      (denial value).

    This is a meta-rate lineup proxy, NOT a learned or counterfactually
    evaluated value, and NOT a win-rate estimate.
    """
    state = task.state
    side = task.side
    own = [int(h) for h in state.picks(side)]
    opp_side = "red" if side == "blue" else "blue"
    opp = [int(h) for h in state.picks(opp_side)]
    s_blue = int(getattr(state, "series_score_blue", 0) or 0)
    s_red = int(getattr(state, "series_score_red", 0) or 0)
    sd = s_blue - s_red
    hid = int(task.expert_hero_id)
    base = ctx.proxy_game_win(own, opp, side, sd)
    if task.phase == "pick":
        after = ctx.proxy_game_win(own + [hid], opp, side, sd)
        delta = after - base
    else:
        after = ctx.proxy_game_win(own, opp + [hid], side, sd)
        delta = base - after
    return float(delta) * REWARD_SCALE


def _whole_game_groups(tasks: list[DecisionTask]) -> list[list[DecisionTask]]:
    """Group already-ordered builder tasks into contiguous game trajectories."""
    groups: list[list[DecisionTask]] = []
    cur_key: tuple[Any, ...] | None = None
    cur: list[DecisionTask] = []
    for t in tasks:
        key = (t.series_id, t.game_index)
        if key != cur_key:
            if cur:
                groups.append(cur)
            cur, cur_key = [], key
        cur.append(t)
    if cur:
        groups.append(cur)
    return groups


def _keep_whole_games(
    groups: list[list[DecisionTask]], cap: int,
) -> list[DecisionTask]:
    kept: list[DecisionTask] = []
    total = 0
    for grp in groups:
        if total >= cap:
            break
        if total + len(grp) > cap and kept:
            break  # never cut a trajectory in half
        kept.extend(grp)
        total += len(grp)
    return kept


def _build_train_arrays(ctx: AlgorithmContext, cutoff: str, seed: int) -> _RLArrays | None:
    t_build = time.perf_counter()
    shim = _training_builder(ctx, cutoff, seed)
    if len(shim.games) == 0:
        return None
    spec = TaskSpec(
        name="p2-offline-rl-train", split="train", bo=0, ban_count=0, seed=seed,
    )
    built = shim.build(spec)  # no sample_limit: keep full trajectories
    if not built.tasks:
        return None
    kept = _keep_whole_games(_whole_game_groups(built.tasks), MAX_TRAIN_DECISIONS)
    if not kept:
        return None
    volumes = _phase_volumes(ctx, cutoff)

    contexts: list[np.ndarray] = []
    next_contexts: list[np.ndarray] = []
    dones: list[float] = []
    flat: list[DecisionTask] = []
    for grp in _whole_game_groups(kept):
        grp = sorted(grp, key=lambda t: int(t.hand_index))
        vecs = [_context_for(t, volumes) for t in grp]
        for k, t in enumerate(grp):
            contexts.append(vecs[k])
            next_contexts.append(vecs[k + 1] if k + 1 < len(vecs) else vecs[k])
            dones.append(0.0 if k + 1 < len(vecs) else 1.0)
            flat.append(t)

    rewards = np.asarray([_proxy_reward(ctx, t) for t in flat], dtype=np.float32)
    return _RLArrays(
        contexts=torch.from_numpy(np.stack(contexts).astype(np.float32)),
        actions=torch.from_numpy(np.asarray([int(t.expert_index) for t in flat], dtype=np.int64)),
        masks=torch.from_numpy(np.stack([np.asarray(t.legal_mask, dtype=bool) for t in flat])),
        rewards=torch.from_numpy(rewards),
        next_contexts=torch.from_numpy(np.stack(next_contexts).astype(np.float32)),
        dones=torch.from_numpy(np.asarray(dones, dtype=np.float32)),
        n_tasks=len(flat),
        cutoff=str(cutoff)[:10],
        build_seconds=time.perf_counter() - t_build,
        n_games=int(len(shim.games)),
        reward_mean=float(rewards.mean()),
        reward_min=float(rewards.min()),
        reward_max=float(rewards.max()),
    )


# ---------------------------------------------------------------------------
# losses -- the ONLY difference between the three arms
# ---------------------------------------------------------------------------


def _policy_loss(
    kind: str, pi_logits: torch.Tensor, actions: torch.Tensor,
    q_values: torch.Tensor, adv_det: torch.Tensor,
) -> torch.Tensor:
    """AWR-weighted BC (IQL/CQL) or -E_pi[Q] + lambda*BC (TD3+BC-style)."""
    nll = -pi_logits.gather(1, actions.unsqueeze(1)).squeeze(1)  # masked log-softmax already
    if kind == "td3_bc":
        probs = pi_logits.softmax(dim=1)
        expected_q = (probs * q_values.detach()).sum(dim=1)
        return -expected_q.mean() + TD3BC_LAMBDA * nll.mean()
    weights = torch.exp((adv_det / AWR_BETA).clamp(-ADV_CLIP, ADV_CLIP))
    weights = weights / (weights.mean() + 1e-8)
    return (weights * nll).mean()


def _fit_bundle(kind: str, arrays: _RLArrays, seed: int) -> tuple[_Bundle, float]:
    """Fit one arm. Identical construction / data / seed / budget for all."""
    t0 = time.perf_counter()
    rng_state = torch.get_rng_state()
    old_threads = torch.get_num_threads()
    try:
        torch.manual_seed(seed)
        torch.set_num_threads(1)  # deterministic CPU execution, no CUDA anywhere
        n_heroes = int(arrays.masks.shape[1])
        c_dim = int(arrays.contexts.shape[1])
        q_net = _HeroScoreNet(n_heroes, c_dim)
        v_net = _StateValueNet(c_dim)
        policy_net = _HeroScoreNet(n_heroes, c_dim)
        for net in (q_net, v_net, policy_net):
            net.train()
        params = (
            list(q_net.parameters()) + list(v_net.parameters()) + list(policy_net.parameters())
        )
        optimizer = torch.optim.Adam(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

        n = arrays.n_tasks
        perm_rng = np.random.default_rng(seed ^ 0xA11CE2)
        for _ in range(EPOCHS):
            order = perm_rng.permutation(n)
            for start in range(0, n, BATCH_SIZE):
                idx = torch.from_numpy(order[start:start + BATCH_SIZE].astype(np.int64))
                ctx_b = arrays.contexts[idx]
                act_b = arrays.actions[idx]
                mask_b = arrays.masks[idx]
                rew_b = arrays.rewards[idx]
                next_b = arrays.next_contexts[idx]
                done_b = arrays.dones[idx]

                q_values = q_net(ctx_b)                       # (B, H)
                v_now = v_net(ctx_b)                          # (B,)
                v_next = v_net(next_b).detach()               # (B,)
                q_data = q_values.gather(1, act_b.unsqueeze(1)).squeeze(1)

                target = (rew_b + GAMMA * (1.0 - done_b) * v_next).clamp(-TARGET_CLIP, TARGET_CLIP)
                q_loss = F.smooth_l1_loss(q_data, target)

                # expectile value head: tau=0.7 on u = Q(s,a_data) - V(s)
                u = q_data.detach() - v_now
                coeff = torch.where(u < 0, 1.0 - TAU, TAU)
                v_loss = (coeff * u.pow(2)).mean()

                if kind == "cql":
                    # discrete CQL: push down logsumexp over legal actions while
                    # raising the data action Q. This is the sole IQL-vs-CQL delta.
                    q_masked = q_values.masked_fill(~mask_b, -1e4)
                    logsumexp_q = torch.logsumexp(q_masked, dim=1)
                    q_loss = q_loss + CQL_ALPHA * (logsumexp_q - q_data).mean()

                pi_logits = policy_net(ctx_b).masked_fill(~mask_b, -1e4)
                pi_logits = F.log_softmax(pi_logits, dim=1)
                loss = q_loss + V_LOSS_WEIGHT * v_loss + _policy_loss(
                    kind, pi_logits, act_b, q_values, u.detach(),
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        for net in (q_net, v_net, policy_net):
            net.eval()
    finally:
        torch.set_rng_state(rng_state)
        torch.set_num_threads(old_threads)

    info = {
        "kind": kind,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "seed": int(seed),
        "reward": "proxy_game_win improvement (meta-rate lineup proxy)",
        "gamma": GAMMA,
        "tau": TAU,
        "cql_alpha": CQL_ALPHA if kind == "cql" else 0.0,
        "td3bc_lambda": TD3BC_LAMBDA if kind == "td3_bc" else 0.0,
        "objective": {
            "iql": "expectile(Q-V, tau=0.7) + TD(Q,r+gamma*V(s')) + AWR-weighted BC",
            "cql": "iql + alpha*(logsumexp_legal Q(s,.) - Q(s,a_data))",
            "td3_bc": "TD(Q,r+gamma*V(s')) + expectile-V + (-E_pi[Q] + lambda*BC)",
        }[kind],
    }
    return _Bundle(q_net, v_net, policy_net, info), time.perf_counter() - t0


# ---------------------------------------------------------------------------
# lazy leak-free model access
# ---------------------------------------------------------------------------


def _ensure_bundle(
    ctx: AlgorithmContext, task: DecisionTask, kind: str,
) -> tuple[_Bundle | None, dict[str, Any]]:
    """Fit lazily; every training row has date < min(train_cutoff, as_of-2d, 9/1)."""
    store = _cache(ctx)
    lag_days = max(2, int(getattr(task.spec, "snapshot_lag_days", 2)))
    safe_date = lagged_snapshot_date(task.as_of_date, lag_days)
    cutoff = min(str(ctx.train_cutoff)[:10], safe_date)
    key = (kind,)
    entry = store.get(key)
    if entry is not None and entry["cutoff"] <= cutoff:
        return entry["bundle"], entry["info"]

    seed = _seed_of(ctx, task)
    arrays = None if ctx.builder is None else _build_train_arrays(ctx, cutoff, seed)
    if arrays is None or arrays.n_tasks == 0:
        info = {
            "kind": kind, "cutoff": cutoff, "n_train_tasks": 0, "n_train_games": 0,
            "fit_seconds": 0.0, "build_seconds": 0.0,
            "fallback": "no builder / no eligible rows: leak-free meta prior used",
        }
        store[key] = {"cutoff": cutoff, "bundle": None, "info": info}
        return None, info

    bundle, fit_seconds = _fit_bundle(kind, arrays, seed)
    info = dict(bundle.info)
    info.update({
        "cutoff": cutoff,
        "n_train_tasks": arrays.n_tasks,
        "n_train_games": arrays.n_games,
        "build_seconds": round(arrays.build_seconds, 3),
        "fit_seconds": round(fit_seconds, 3),
        "reward_mean": round(arrays.reward_mean, 6),
        "reward_min": round(arrays.reward_min, 6),
        "reward_max": round(arrays.reward_max, 6),
        "n_heroes": int(arrays.masks.shape[1]),
        "context_dim": int(arrays.contexts.shape[1]),
        "volumes": _phase_volumes(ctx, cutoff),
    })
    bundle.info = info
    store[key] = {"cutoff": cutoff, "bundle": bundle, "info": info}
    return bundle, info


def _score(task: DecisionTask, ctx: AlgorithmContext, kind: str) -> np.ndarray:
    bundle, info = _ensure_bundle(ctx, task, kind)
    if bundle is None:
        base = ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate
        scores = np.log(np.clip(np.asarray(base, dtype=np.float64), 1e-4, 1.0))
        task.meta["p2_offline_rl_fallback"] = info.get("fallback", "fallback")
    else:
        ctx_vec = torch.from_numpy(_context_for(task, info["volumes"])).unsqueeze(0)
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with torch.no_grad():
                scores = bundle.policy_net(ctx_vec)[0].detach().cpu().numpy()
        finally:
            torch.set_num_threads(old_threads)
    return legal_probs(scores, task.legal_mask)


# ---------------------------------------------------------------------------
# registered scorers
# ---------------------------------------------------------------------------


@register(
    "discrete_iql",
    description=(
        "Discrete IQL: expectile(tau=0.7) value/Q regression + advantage-weighted "
        "BC on a small CPU MLP (mechanism test only)"
    ),
    surrogate=True,
    reused_asset=_REUSED,
    caveats=(
        _SURROGATE_CAVEAT
        + ". Reward is ctx.proxy_game_win improvement (meta-rate lineup proxy), "
        "not a trained value or OPE return; Q advantages are not decision quality. "
        "Offline labels are reconstructed build_sequence slots, not human timestamps. "
        "Shares data/features/network/budget with discrete_cql and td3_bc_discrete; "
        "supervised anchor is the untouched masked_bc scorer."
    ),
)
def discrete_iql(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _score(task, ctx, "iql")


@register(
    "discrete_cql",
    description=(
        "Discrete CQL: discrete_iql plus the CQL logsumexp conservatism penalty; "
        "network/data/optimizer identical to discrete_iql (mechanism test only)"
    ),
    surrogate=True,
    reused_asset=_REUSED,
    caveats=(
        _SURROGATE_CAVEAT
        + ". IQL and CQL differ ONLY by alpha*(logsumexp_legal Q(s,.) - Q(s,a_data)); "
        "alpha=1.0 was fixed a priori, not tuned by OPE. CQL's lower-bound theory "
        "needs coverage and a calibrated alpha, neither established here. Reward is "
        "the same proxy_game_win improvement proxy; no win-rate claim."
    ),
)
def discrete_cql(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _score(task, ctx, "cql")


@register(
    "td3_bc_discrete",
    description=(
        "Discrete TD3+BC analogue: Q-gradient policy update (-E_pi[Q]) plus "
        "lambda*BC on the same small CPU MLP (mechanism test only)"
    ),
    surrogate=True,
    reused_asset=_REUSED,
    caveats=(
        _SURROGATE_CAVEAT
        + ". No clipped double-Q / target actor: this is a discrete analogue that "
        "keeps the shared network and backup so only the policy objective changes. "
        "lambda=1.0 fixed a priori. Reward is the same proxy_game_win improvement "
        "proxy; Q values are not calibrated probabilities and no win-rate claim is made."
    ),
)
def td3_bc_discrete(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    return _score(task, ctx, "td3_bc")


__all__ = ["discrete_iql", "discrete_cql", "td3_bc_discrete"]
