"""S9: small sequence (GRU) opponent-style scorer for the KPL BP benchmark.

Registered scorer
-----------------
``seq_opponent_gru`` -- a deterministic CPU GRU (hero-token embedding 32,
hidden 64, one layer) over the *chronological prefix* of the current game's
``(phase, side, hero)`` tokens plus per-hero used-pool flags.  It emits a
logit per hero which is converted by :func:`kplbp.bench.algorithms.legal_probs`
into a legal-only probability vector (zero illegal mass, positive legal mass,
sums to one).

EXACT SUPERVISION TARGET
------------------------
For every reconstructed historical decision ``t`` built from games dated
strictly before the leak-free cutoff, one training row is

    input  = prefix_token_ids(t.state)  +  used_pool_flags(t.state, t.side)
    target = t.expert_index

i.e. the hero that the *acting side* actually picked/banned at that step.  This
is the **conditional next action** ``P(next hero | observed chronological
prefix, used pools)``.  The offline archive stores a coach label only for the
side whose turn it is; it contains no separate, side-tagged "opponent action"
label, so the literal "next opponent action" target is not identifiable from
``ctx.builder.games``.  Consequently this is a next-token action model.  In a
deployment context such a model would be read as "what the opposing coach is
likely to do next"; in this benchmark the very same next-token distribution is
scored against the acting side's logged action, which is the only available
label.  It is **not** an estimated opponent policy, not a best response, and
not the deployed selector.

Leakage discipline
------------------
The fit uses only games with ``date_str < cutoff`` where

    cutoff = min(str(ctx.train_cutoff)[:10],
                 lagged_snapshot_date(task.as_of_date, lag),
                 TRAIN_WINDOW_END)

with ``lag = max(2, task.spec.snapshot_lag_days)`` (91m snapshot leakage,
reports/research_conclusions_202611.md section 1) and ``TRAIN_WINDOW_END =
"2026-09-01"`` (the benchmark's own train window; for the configured S9 forward
protocol this third cap is inactive).  Historical order is the project's
``build_sequence`` template reconstruction.  Evaluation order is the *real*
chronological ``bp_list`` order of the 2026-11 forward games.  This train/eval
order skew is a documented limitation, not a fixed bug.

Determinism / cache
-------------------
One GRU is fitted lazily and cached on ``ctx`` (``_s9_seq_opponent_cache``);
an earlier-cutoff task forces a strictly tighter refit.  All tensors are CPU,
``torch.manual_seed(seed)`` is used before construction and RNG state is
restored afterwards, row order comes from a fixed ``np.random.default_rng``,
and CPU thread count is pinned to 1 inside fit and inference.  No file is
written and no CUDA device is touched.

Integration note (deliberately NOT done here)
---------------------------------------------
``@register`` runs at import time; the runner imports optional modules
explicitly.  The integrating runner must add one line::

    import kplbp.bench.algo_sequence_opponent  # noqa: F401  -- registers S9 scorer

That edit is outside this file's write scope.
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

__all__ = [
    "seq_opponent_gru",
    "SeqOpponentGRU",
    "prefix_token_ids",
    "used_pool_flags",
]

# ---------------------------------------------------------------------------
# hyperparameters (all fixed; not tuned on KPL test/forward data)
# ---------------------------------------------------------------------------

#: Hard benchmark train-window cap; matches TaskBuilder.DEFAULT_SPLIT_WINDOWS.
TRAIN_WINDOW_END = "2026-09-01"
EMBED_DIM = 32
HIDDEN_DIM = 64
N_LAYERS = 1
EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 1e-5
MAX_TRAIN_GAMES = 400
MAX_TRAIN_TASKS = 4000

_CACHE_ATTR = "_s9_seq_opponent_cache"

#: Required verdict, verbatim, followed by the mechanism-specific caveats.
_CAVEAT = (
    "MECHANISM TEST ONLY: sequence supervised on reconstructed historical order, "
    "evaluated on real chronological forward order; NOT the deployed selector; "
    "no win-rate claim. "
)
_CAVEAT_EXTRA = (
    "The supervised label is t.expert_index of the acting side (conditional next "
    "token), because the archive has no side-tagged opponent-action label; this "
    "is a next-token imitation model, not an opponent policy or a best response. "
    "Embedding 32 / GRU hidden 64 / 1 layer, CPU only, fixed seed, one fit cached "
    "on ctx. Used-pool flags are per-hero indicators for the acting side and the "
    "opponent side (current-game picks/bans plus fearless series pools). "
    "Train cutoff = min(train_cutoff, as_of-2d, 2026-09-01), strictly earlier games "
    "only. No Top-3, NLL or win-rate gain is claimed or implied."
)


# ---------------------------------------------------------------------------
# tokenisation helpers (shared by fit and inference -- identical feature path)
# ---------------------------------------------------------------------------


def _pos(ctx: AlgorithmContext) -> dict[int, int]:
    return {int(h): i for i, h in enumerate(ctx.hero_ids)}


def _vocab(n_heroes: int) -> tuple[int, int, int]:
    """Return ``(bos_id, pad_id, vocab_size)`` for the joint token space."""
    bos = 4 * int(n_heroes)          # 4 = 2 phases x 2 sides
    pad = bos + 1
    return bos, pad, pad + 1


def _token_id(phase: str, side: str, hero_index: int, n_heroes: int) -> int:
    return (2 * int(phase == "pick") + int(side == "red")) * int(n_heroes) + int(hero_index)


def _bans(state: Any, side: str) -> list[int]:
    fn = getattr(state, "bans", None)
    return [int(h) for h in fn(side)] if callable(fn) else []


def _used_heroes(state: Any, side: str) -> set[int]:
    """Fearless series pool unioned with this game's picks and bans."""
    fn = getattr(state, "used", None)
    used = {int(h) for h in fn(side)} if callable(fn) else set()
    picks = getattr(state, "picks", None)
    if callable(picks):
        used |= {int(h) for h in picks(side)}
    used |= set(_bans(state, side))
    return used


def prefix_token_ids(state: Any, pos: dict[int, int], n_heroes: int) -> list[int]:
    """Chronological ``(phase, side, hero)`` tokens before the current decision.

    The BOS token is always present so even the first decision has one GRU step.
    DraftState stores picks/bans in application order; walking the environment's
    own ``sequence`` template and consuming each (phase, side) list from the
    front therefore reproduces the exact prefix that was applied.
    """
    bos, _, _ = _vocab(n_heroes)
    ids = [bos]
    step = int(getattr(state, "step", 0))
    sequence = getattr(state, "sequence", None)

    if sequence is None:  # BlindPickState: 5 blue picks, then 5 red picks
        for s in range(min(step, 10)):
            side = "blue" if s < 5 else "red"
            k = s if s < 5 else s - 5
            picks = list(state.picks(side))
            if k >= len(picks):
                break
            j = pos.get(int(picks[k]))
            if j is not None:
                ids.append(_token_id("pick", side, j, n_heroes))
        return ids

    cursor = {("ban", "blue"): 0, ("ban", "red"): 0,
              ("pick", "blue"): 0, ("pick", "red"): 0}
    for s in range(min(step, len(sequence))):
        phase, side = sequence[s]
        column = _bans(state, side) if phase == "ban" else list(state.picks(side))
        key = (phase, side)
        k = cursor[key]
        if k >= len(column):
            break
        j = pos.get(int(column[k]))
        cursor[key] = k + 1
        if j is not None:
            ids.append(_token_id(phase, side, j, n_heroes))
    return ids


def used_pool_flags(state: Any, side: str, pos: dict[int, int],
                    n_heroes: int) -> np.ndarray:
    """Flat ``[own_used(2 excluded) | opp_used]`` per-hero indicator vector."""
    flags = np.zeros((2, int(n_heroes)), dtype=np.float32)
    opp = "red" if side == "blue" else "blue"
    for row, s in enumerate((side, opp)):
        for hid in _used_heroes(state, s):
            j = pos.get(int(hid))
            if j is not None:
                flags[row, j] = 1.0
    return flags.ravel()


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------


class SeqOpponentGRU(nn.Module):
    """Small causal GRU prefix reader with a used-pool-conditioned readout."""

    def __init__(self, n_heroes: int, vocab_size: int, pad_id: int) -> None:
        super().__init__()
        self.n_heroes = int(n_heroes)
        self.embedding = nn.Embedding(int(vocab_size), EMBED_DIM, padding_idx=int(pad_id))
        self.gru = nn.GRU(EMBED_DIM, HIDDEN_DIM, num_layers=N_LAYERS, batch_first=True)
        self.readout = nn.Sequential(
            nn.Linear(HIDDEN_DIM + 2 * self.n_heroes, HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(HIDDEN_DIM, self.n_heroes),
        )

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor,
                used: torch.Tensor) -> torch.Tensor:
        """Return logits ``(batch, n_heroes)``.

        PAD embeddings are zero and sit after all real tokens; because the GRU
        is causal, gathering the output at ``lengths - 1`` gives exactly the
        hidden state after the last real token.
        """
        emb = self.embedding(tokens)                      # (B, T, 32)
        output, _ = self.gru(emb)                         # (B, T, 64)
        last = (lengths.to(dtype=torch.long) - 1).clamp(min=0)
        idx = last.view(-1, 1, 1).expand(-1, 1, HIDDEN_DIM)
        h = output.gather(1, idx).squeeze(1)              # (B, 64)
        return self.readout(torch.cat((h, used), dim=-1)) # (B, H)


def _masked_next_action_ce(logits: torch.Tensor, experts: torch.Tensor,
                           masks: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of the expert action restricted to the legal subset."""
    logp = F.log_softmax(logits.masked_fill(~masks, -1e4), dim=1)
    return -logp.gather(1, experts.to(dtype=torch.long).unsqueeze(1)).mean()


# ---------------------------------------------------------------------------
# training arrays / fit
# ---------------------------------------------------------------------------


@dataclass
class _TrainArrays:
    tokens: torch.Tensor   # (N, T) int64
    lengths: torch.Tensor  # (N,) int64
    used: torch.Tensor     # (N, 2H) float32
    experts: torch.Tensor  # (N,) int64
    masks: torch.Tensor    # (N, H) bool
    n_tasks: int
    n_games: int
    cutoff: str
    build_seconds: float
    max_prefix_len: int


def _cutoff(ctx: AlgorithmContext, task: DecisionTask) -> tuple[str, str]:
    """Return ``(requested_cutoff, effective_cutoff)``; both are exclusive."""
    lag = max(2, int(getattr(task.spec, "snapshot_lag_days", 2)))
    lagged = lagged_snapshot_date(task.as_of_date, lag)
    requested = min(str(ctx.train_cutoff)[:10], lagged)
    return requested, min(requested, TRAIN_WINDOW_END)


def _eligible_games(ctx: AlgorithmContext, cutoff: str):
    if ctx.builder is None:
        return None
    games = ctx.builder.games
    if "date_str" not in games.columns:
        return None
    return games[games["date_str"] < cutoff]  # strictly earlier, never same-day


def _seed_of(ctx: AlgorithmContext, task: DecisionTask) -> int:
    value = getattr(ctx, "s9_seed", None)
    if value is None:
        value = getattr(task.spec, "seed", 42)
    return int(value)


def _build_train_arrays(ctx: AlgorithmContext, cutoff: str, seed: int) -> _TrainArrays | None:
    """Reconstruct train decisions with the benchmark's own TaskBuilder."""
    t_build = time.perf_counter()
    games = _eligible_games(ctx, cutoff)
    if games is None or len(games) == 0:
        return None

    max_games = int(getattr(ctx, "s9_max_train_games", MAX_TRAIN_GAMES))
    if max_games > 0 and len(games) > max_games:
        match_ids = np.asarray(sorted(games["match_id"].astype(str).unique()))
        rng = np.random.default_rng(seed ^ 0x59E7)
        n_pick = min(len(match_ids), max(1, max_games // 4))
        chosen = set(str(x) for x in match_ids[rng.choice(len(match_ids), n_pick, replace=False)])
        games = games[games["match_id"].astype(str).isin(chosen)]

    # Shallow copy: shares table / hero_ids / _pos but never mutates ctx.builder.
    shim = copy.copy(ctx.builder)
    shim.games = games.copy()
    spec = TaskSpec(
        name="s9-sequence-train", split="train", bo=0, ban_count=0, seed=seed,
        sample_limit=int(getattr(ctx, "s9_max_train_tasks", MAX_TRAIN_TASKS)),
    )
    tasks = shim.build(spec).tasks
    if not tasks:
        return None

    pos = _pos(ctx)
    n_heroes = int(ctx.n_heroes)
    seqs = [prefix_token_ids(t.state, pos, n_heroes) for t in tasks]
    max_len = max(len(s) for s in seqs)
    tokens = np.zeros((len(tasks), max_len), dtype=np.int64)
    lengths = np.asarray([len(s) for s in seqs], dtype=np.int64)
    for i, s in enumerate(seqs):
        tokens[i, : len(s)] = s
    used = np.stack([used_pool_flags(t.state, t.side, pos, n_heroes) for t in tasks])
    experts = np.asarray([int(t.expert_index) for t in tasks], dtype=np.int64)
    masks = np.stack([np.asarray(t.legal_mask, dtype=bool) for t in tasks])

    return _TrainArrays(
        tokens=torch.from_numpy(tokens),
        lengths=torch.from_numpy(lengths),
        used=torch.from_numpy(np.ascontiguousarray(used, dtype=np.float32)),
        experts=torch.from_numpy(experts),
        masks=torch.from_numpy(masks),
        n_tasks=len(tasks),
        n_games=int(len(games)),
        cutoff=str(cutoff)[:10],
        build_seconds=time.perf_counter() - t_build,
        max_prefix_len=int(max_len),
    )


def _fit_model(arrays: _TrainArrays, seed: int, n_heroes: int) -> tuple[nn.Module, float, float]:
    """Fit one GRU; RNG state and thread count are restored on exit."""
    t0 = time.perf_counter()
    rng_state = torch.get_rng_state()
    n_threads = torch.get_num_threads()
    last_loss = float("nan")
    try:
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        _, pad_id, vocab_size = _vocab(n_heroes)
        model: nn.Module = SeqOpponentGRU(n_heroes, vocab_size, pad_id)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
        )
        n = int(arrays.tokens.shape[0])
        perm_rng = np.random.default_rng(int(seed) ^ 0xA5E9)
        model.train()
        for _ in range(EPOCHS):
            order = perm_rng.permutation(n)
            for start in range(0, n, BATCH_SIZE):
                idx = torch.from_numpy(order[start : start + BATCH_SIZE].astype(np.int64))
                logits = model(arrays.tokens[idx], arrays.lengths[idx], arrays.used[idx])
                loss = _masked_next_action_ce(logits, arrays.experts[idx], arrays.masks[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                last_loss = float(loss.detach().item())
        model.eval()
    finally:
        torch.set_rng_state(rng_state)
        torch.set_num_threads(n_threads)
    return model, time.perf_counter() - t0, last_loss


def _ensure_model(ctx: AlgorithmContext, task: DecisionTask) -> tuple[nn.Module | None, dict[str, Any]]:
    """Return the leak-free fitted GRU for this decision, fitting lazily."""
    store = getattr(ctx, _CACHE_ATTR, None)
    if store is None:
        store = {}
        setattr(ctx, _CACHE_ATTR, store)

    seed = _seed_of(ctx, task)
    requested, cutoff = _cutoff(ctx, task)
    entry = store.get(seed)
    if entry is not None and entry["cutoff"] <= cutoff:
        # An older-cutoff fit is a strict subset of this decision's safe history.
        return entry["model"], entry["info"]

    arrays = None if ctx.builder is None else _build_train_arrays(ctx, cutoff, seed)
    if arrays is None or arrays.n_tasks == 0:
        info: dict[str, Any] = {
            "cutoff": cutoff, "requested_cutoff": requested, "seed": seed,
            "n_train_tasks": 0, "n_train_games": 0,
            "build_seconds": 0.0, "fit_seconds": 0.0,
            "fallback": "no builder / no eligible train rows: leak-free meta prior used",
        }
        store[seed] = {"cutoff": cutoff, "model": None, "info": info}
        return None, info

    model, fit_seconds, last_loss = _fit_model(arrays, seed, int(ctx.n_heroes))
    info = {
        "cutoff": cutoff, "requested_cutoff": requested, "seed": seed,
        "n_train_tasks": arrays.n_tasks, "n_train_games": arrays.n_games,
        "build_seconds": round(arrays.build_seconds, 3),
        "fit_seconds": round(fit_seconds, 3),
        "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "embed_dim": EMBED_DIM, "hidden_dim": HIDDEN_DIM, "layers": N_LAYERS,
        "max_prefix_len": arrays.max_prefix_len,
        "final_train_batch_loss": round(last_loss, 5),
        "device": "cpu",
    }
    store[seed] = {"cutoff": cutoff, "model": model, "info": info}
    return model, info


# ---------------------------------------------------------------------------
# scorer
# ---------------------------------------------------------------------------


@register(
    "seq_opponent_gru",
    description=(
        "Small deterministic CPU GRU over the chronological (phase, side, hero) "
        "token prefix plus used-pool flags; conditional next-action imitation"
    ),
    surrogate=True,
    reused_asset="ctx.builder.games via TaskBuilder reconstruction (train-only, as_of-2d lagged)",
    caveats=_CAVEAT + _CAVEAT_EXTRA,
)
def seq_opponent_gru(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray:
    """Return a legal-only distribution over the acting side's next hero."""
    model, info = _ensure_model(ctx, task)
    if model is None:
        base = ctx.table.meta_ban_rate if task.phase == "ban" else ctx.table.meta_pick_rate
        scores = np.log(np.clip(np.asarray(base, dtype=np.float64), 1e-4, 1.0))
        scores += 0.25 * ctx.lagged_meta(task.as_of_date)
        task.meta["s9_seq_status"] = "fallback:no_builder_or_no_eligible_history"
        task.meta["s9_seq_cutoff"] = info["cutoff"]
    else:
        pos = _pos(ctx)
        n_heroes = int(ctx.n_heroes)
        ids = prefix_token_ids(task.state, pos, n_heroes)
        tok = torch.from_numpy(np.asarray(ids, dtype=np.int64)[None, :])
        lengths = torch.tensor([len(ids)], dtype=torch.int64)
        used = torch.from_numpy(used_pool_flags(task.state, task.side, pos, n_heroes)[None, :])
        n_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with torch.no_grad():
                logits = model(tok, lengths, used)[0].detach().cpu().numpy()
        finally:
            torch.set_num_threads(n_threads)
        scores = np.asarray(logits, dtype=np.float64)
        task.meta.update({
            "s9_seq_status": "fitted",
            "s9_seq_cutoff": info["cutoff"],
            "s9_seq_n_train_tasks": int(info["n_train_tasks"]),
            "s9_seq_fit_seconds": float(info.get("fit_seconds", 0.0)),
            "s9_seq_prefix_len": int(len(ids)),
            "s9_seq_device": "cpu",
            "s9_seq_supervision": "conditional_next_action:t.expert_index",
        })
    return legal_probs(scores, task.legal_mask)
