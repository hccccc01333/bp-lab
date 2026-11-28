"""Strict adapter for the deployed v29np selector (Research Lab A06).

The deployed system is two *separate* heads served through
``kplbp.rl.selector_runtime.SelectorAssist.topk``:

* ban  -- ``runs/selector_v29_ens_ban.pt`` (SetAttention, 8 seeds, input_dim=50,
  ``pool_topk=15``, 20 player-pool columns);
* pick -- ``runs/selector_v29np_ens_pick.pt`` (masked MLP, 8 seeds,
  input_dim=30, ``pool_topk=15``, no player columns).

It scores only the historical candidate pool (base v12 top-15 union v9 top-15)
and has no faithful full-legal-pool scoring mode: its listwise features include
base-model rank/z-score and, for the ban head, attention *over the candidate
set*.  Rescoring all legal heroes would change the model itself.

Consequently this adapter never invents scores.  ``fit`` verifies every asset
the real serve path needs; if any is absent it sets ``status="unavailable"``
with a concrete ``unavailable_reason`` and ``predict`` raises
:class:`BaselineUnavailable`.  When the assets are genuinely present (or a test
injects a stub scorer), predictions use only legal candidates, report
``candidate_policy="selector_top15_union"`` and expose the historical candidate
mask in ``Prediction.meta``.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from research.core.interfaces import BPPolicy, Prediction, to_prob_vector

#: The only candidate policy this deployed selector can honestly claim.
HISTORICAL_CANDIDATE_POLICY = "selector_top15_union"

BAN_CHECKPOINT = "selector_v29_ens_ban.pt"
PICK_CHECKPOINT = "selector_v29np_ens_pick.pt"
#: Rolled back on 2026-11-18; NOT part of the deployed v29np system.
ROLLED_BACK_BAN_CHECKPOINT = "selector_v31raw_ens_ban.pt"

BASE_MODEL_DIR = Path("runs/agent_kpl_v12_patch")
V9_MODEL_DIRS = (
    Path("runs/bc_seq_v9a42"),
    Path("runs/bc_seq_v9a43"),
)
RELATIONS_PATH = Path("data/processed/camp_hero_relations_ui.jsonl")
META_PRIOR_PATH = Path("data/processed/91m/meta_prior.npz")
RANKED_META_PATH = Path("data/processed/camp_ranked_meta.npz")
FEATURE_SPEC_PATH = Path("data/models/feature_spec_full.json")
HEROES_PATH = Path("data/processed/heroes.parquet")
PLAYER_POOL_CUTOFF = "2026-07-01"


class BaselineUnavailable(RuntimeError):
    """Raised when the real selector cannot be wired or scored faithfully."""


@dataclass
class _SelectorStack:
    """The loaded real serve path (or a test stub with the same narrow API)."""

    assists: dict[str, Any]
    runtime: Any
    hero_ids: tuple[int, ...] = ()
    checkpoints: dict[str, Path] | None = None


def _raw_games_candidates() -> tuple[Path, ...]:
    """Where the serve path looks for the prematch games archive."""
    root = os.environ.get("KPL_SOURCE_ROOT", "external_source")
    return (
        Path(root) / "data" / "processed" / "prematch_games_raw.jsonl",
        Path("data/processed/prematch_games_raw.jsonl"),
    )


def _missing_required_assets(ckpt_dir: Path) -> list[str]:
    """Return concrete missing files/symbols, never a vague availability flag."""
    missing: list[str] = []
    for name in (BAN_CHECKPOINT, PICK_CHECKPOINT):
        p = ckpt_dir / name
        if not p.is_file():
            missing.append(str(p))
    for path in (
        BASE_MODEL_DIR / "policy_ppo.pt",
        BASE_MODEL_DIR / "policy_seq.pt",
        BASE_MODEL_DIR / "policy_seq_s43.pt",
        BASE_MODEL_DIR / "hero_meta.npz",
        BASE_MODEL_DIR / "patch_descriptors.npz",
        *(d / "policy_seq.pt" for d in V9_MODEL_DIRS),
        RELATIONS_PATH,
        META_PRIOR_PATH,
        RANKED_META_PATH,
        FEATURE_SPEC_PATH,
        HEROES_PATH,
    ):
        if not Path(path).is_file():
            missing.append(str(path))
    raw = _raw_games_candidates()
    if not any(p.is_file() for p in raw):
        missing.append("prematch games archive: " + " OR ".join(str(p) for p in raw))
    return missing


def _import_serve_path() -> dict[str, Any]:
    """Import the real selector stack lazily (keeps the contract import light)."""
    root = Path(__file__).resolve().parents[2]
    for cand in (root / "src", root / "scripts"):
        if str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    import json

    import pandas as pd
    import torch
    import train_bc_seq
    from evaluate_camp_relation_prior import load_relation_matrices

    from kplbp.env.draft import HeroTable, apply_meta_override
    from kplbp.rl.policy import DraftPolicy
    from kplbp.rl.selector_runtime import BLEND_W, load_selector_assist
    from kplbp.rl.seq_policy import SeqDraftPolicy
    from kplbp.rl.seq_runtime import SeqBlendRuntime

    return {
        "json": json,
        "pd": pd,
        "torch": torch,
        "load_relation_matrices": load_relation_matrices,
        "HeroTable": HeroTable,
        "apply_meta_override": apply_meta_override,
        "DraftPolicy": DraftPolicy,
        "SeqDraftPolicy": SeqDraftPolicy,
        "SeqBlendRuntime": SeqBlendRuntime,
        "load_selector_assist": load_selector_assist,
        "BLEND_W": BLEND_W,
        "build_player_context": train_bc_seq.build_player_context,
    }


def _load_selector_stack(ckpt_dir: Path, device: str) -> _SelectorStack:
    """Build the exact serve runtime from ``scripts/forward_nov.py``."""
    mod = _import_serve_path()
    torch = mod["torch"]
    heroes = mod["pd"].read_parquet(HEROES_PATH)
    hero_ids = sorted(
        int(h)
        for h in mod["json"].loads(
            FEATURE_SPEC_PATH.read_text(encoding="utf-8")
        )["hero_ids"]
    )
    table = mod["HeroTable"].from_frame(heroes, hero_ids)
    mod["apply_meta_override"](table, BASE_MODEL_DIR / "hero_meta.npz")
    ppo = mod["DraftPolicy"].load(BASE_MODEL_DIR / "policy_ppo.pt")
    s1 = mod["SeqDraftPolicy"].load(BASE_MODEL_DIR / "policy_seq.pt")
    s2 = mod["SeqDraftPolicy"].load(BASE_MODEL_DIR / "policy_seq_s43.pt")
    runtime = mod["SeqBlendRuntime"](
        ppo=ppo, seq=s1, seq2=s2, table=table,
        seq_weights=mod["BLEND_W"], temperature=1.0,
    )
    name_to_id = dict(
        zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int))
    )
    counter, duo, trio, _stats = mod["load_relation_matrices"](
        RELATIONS_PATH, table.hero_ids, name_to_id
    )
    rel_ids = tuple(int(h) for h in table.hero_ids)
    runtime.set_relation_prior(
        counter=counter, duo=duo, trio=trio, hero_ids=rel_ids,
        alpha_pick=0.0, alpha_ban=0.0, w_duo_pick=0.5, w_duo_ban=1.0,
    )
    meta = np.load(META_PRIOR_PATH)
    runtime.set_meta_prior(
        dates=tuple(str(x) for x in meta["dates"].tolist()),
        matrix=meta["prior"],
        hero_ids=tuple(int(x) for x in meta["hero_ids"].tolist()),
        alpha=0.40,
    )
    raw_path = next(p for p in _raw_games_candidates() if p.is_file())
    _lineups, _vocab, pool, _form_map = mod["build_player_context"](
        raw_path, table, PLAYER_POOL_CUTOFF
    )
    runtime.player_pool = torch.as_tensor(pool, dtype=torch.float32)
    v9_paths = [d / "policy_seq.pt" for d in V9_MODEL_DIRS]
    assists: dict[str, Any] = {}
    checkpoints: dict[str, Path] = {}
    for phase, name in (("ban", BAN_CHECKPOINT), ("pick", PICK_CHECKPOINT)):
        path = ckpt_dir / name
        assists[phase] = mod["load_selector_assist"](
            base=runtime,
            v9_paths=v9_paths,
            selector_path=path,
            counter=counter,
            duo=duo,
            rel_hero_ids=rel_ids,
            ranked_meta_path=RANKED_META_PATH,
        )
        checkpoints[phase] = path
    return _SelectorStack(
        assists=assists, runtime=runtime,
        hero_ids=tuple(int(h) for h in table.hero_ids),
        checkpoints=checkpoints,
    )


def _validate_stack(stack: _SelectorStack) -> None:
    """Reject a stack that cannot actually score both deployed heads."""
    for phase in ("ban", "pick"):
        if stack.assists.get(phase) is None:
            raise BaselineUnavailable(f"deployed {phase} head is not loaded")
    ban = stack.assists["ban"]
    if getattr(ban, "use_player", False) and getattr(
        stack.runtime, "player_pool", None
    ) is None:
        raise BaselineUnavailable(
            "deployed ban head needs 20 player-pool feature columns (input_dim=50) "
            "but runtime.player_pool is None; rebuild it from the prematch games "
            "archive at " + " OR ".join(str(p) for p in _raw_games_candidates())
        )


class V29NPPolicy(BPPolicy):
    """Adapter for the deployed v29np selector; fails loudly if unwireable.

    ``fit`` does not train anything: the deployed checkpoints are frozen.  It
    verifies assets, loads the real serve path and records ``status`` /
    ``unavailable_reason``.  Pass ``strict=True`` to also raise from ``fit``.
    """

    name = "v29np_deployed_selector"
    family = "selector_ensemble"
    candidate_policy = HISTORICAL_CANDIDATE_POLICY

    def __init__(
        self,
        ckpt_dir: str | Path = "runs",
        device: str = "cpu",
        *,
        strict: bool = False,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.device = str(device)
        self.strict = bool(strict)
        self.status = "uninitialized"
        self.unavailable_reason = ""
        self.training_validity = "unknown"
        self.stack: _SelectorStack | None = None

    def _mark_unavailable(self, reason: str) -> None:
        self.status = "unavailable"
        self.unavailable_reason = reason
        self.stack = None

    def _fail(self, reason: str) -> None:
        self._mark_unavailable(reason)
        if self.strict:
            raise BaselineUnavailable(reason)

    def fit(
        self,
        train_tasks: Sequence[Any] | None = None,
        val_tasks: Sequence[Any] | None = None,
    ) -> V29NPPolicy:
        """Load the frozen deployed selector; record, never fake, failures."""
        del train_tasks, val_tasks  # frozen checkpoints; no fitting is performed
        missing = _missing_required_assets(self.ckpt_dir)
        if missing:
            self._fail("missing required assets: " + "; ".join(missing))
            return self
        try:
            stack = _load_selector_stack(self.ckpt_dir, self.device)
            _validate_stack(stack)
        except BaselineUnavailable as exc:
            self._fail(str(exc))
            return self
        except Exception as exc:  # noqa: BLE001 - record any wiring failure
            self._fail(
                f"failed to wire deployed selector: {type(exc).__name__}: {exc}"
            )
            return self
        self.stack = stack
        self.status = "ready"
        self.unavailable_reason = ""
        return self

    def predict(self, task: Any) -> Prediction:
        """Score one ``DecisionTask`` with the real deployed selector."""
        if self.status != "ready" or self.stack is None:
            reason = self.unavailable_reason or "fit() has not been called"
            raise BaselineUnavailable(f"v29np selector unavailable: {reason}")
        return self._score_task(task, self.stack)

    @staticmethod
    def _hero_ids(task: Any, n: int) -> tuple[int, ...]:
        """Resolve the task's hero action space in table order."""
        state = getattr(task, "state", None)
        table = getattr(state, "hero_table", None)
        ids = getattr(table, "hero_ids", None)
        if ids is None:
            ids = getattr(task, "hero_ids", None)
        if ids is None:
            ids = tuple(range(n))
        out = tuple(int(h) for h in ids)
        if len(out) != n:
            raise BaselineUnavailable(
                f"hero action space has {len(out)} ids but legal_mask has {n}"
            )
        return out

    @staticmethod
    def _base_full_pool_probs(assist: Any, legal: np.ndarray) -> list[float]:
        """Base v12 full-legal-pool probabilities (NOT selector scores)."""
        obj = getattr(assist, "last_logits12", None)
        if obj is None:
            return []
        try:
            values = obj.detach().cpu().numpy() if hasattr(obj, "detach") else obj
            arr = np.clip(
                np.asarray(values, dtype=np.float64).reshape(-1), -1e9, 1e9
            )
        except Exception:  # noqa: BLE001 - base probs are optional metadata
            return []
        if len(arr) != len(legal) or not bool(legal.any()):
            return []
        shifted = arr[legal] - float(arr[legal].max())
        exp = np.exp(shifted)
        out = np.zeros(len(arr), dtype=np.float64)
        out[legal] = exp / exp.sum()
        return [float(x) for x in out]

    def _score_task(self, task: Any, stack: _SelectorStack) -> Prediction:
        """Convert the selector's restricted-pool ranking into a Prediction."""
        phase = str(getattr(task, "phase", "pick")).lower()
        if phase not in ("ban", "pick"):
            raise BaselineUnavailable(f"unsupported task phase: {phase!r}")
        assist = stack.assists.get(phase)
        if assist is None:
            raise BaselineUnavailable(f"deployed {phase} head is not loaded")
        legal = np.asarray(task.legal_mask, dtype=bool)
        if legal.ndim != 1 or len(legal) == 0 or not bool(legal.any()):
            raise BaselineUnavailable("task has no legal actions")
        hero_ids = self._hero_ids(task, len(legal))
        pos = {hid: i for i, hid in enumerate(hero_ids)}

        runtime = stack.runtime
        if runtime is not None and hasattr(runtime, "current_date"):
            runtime.current_date = str(getattr(task, "as_of_date", ""))[:10] or None
        team_ctx = getattr(getattr(task, "meta", None), "get", lambda _k: None)(
            "team_context"
        )
        if team_ctx and hasattr(assist, "set_team_context"):
            assist.set_team_context(*team_ctx)

        started = time.perf_counter()
        out = assist.topk(task.state, k=max(len(legal), 15))
        entries = list(out.get("selector") or []) if isinstance(out, dict) else []
        if not entries:
            raise BaselineUnavailable(
                f"deployed {phase} head returned no selector candidates"
            )
        raw_ids = [int(e["hero_id"]) for e in entries]
        raw_scores = np.asarray([float(e["score"]) for e in entries], dtype=np.float64)
        if not np.all(np.isfinite(raw_scores)):
            raise BaselineUnavailable("selector returned non-finite scores")
        keep = [
            j for j, hid in enumerate(raw_ids)
            if hid in pos and bool(legal[pos[hid]])
        ]
        if not keep:
            raise BaselineUnavailable(
                f"deployed {phase} head returned no legal candidate"
            )
        kept_ids = [raw_ids[j] for j in keep]
        idx = [pos[hid] for hid in kept_ids]
        z = raw_scores[keep] - float(raw_scores[keep].max())
        probs = np.exp(z)
        probs /= probs.sum()
        candidate_mask = np.zeros(len(legal), dtype=bool)
        candidate_mask[idx] = True
        latency_ms = (time.perf_counter() - started) * 1000.0

        expert = getattr(task, "expert_index", None)
        coverage = None
        if expert is not None and 0 <= int(expert) < len(candidate_mask):
            coverage = float(bool(candidate_mask[int(expert)]))
        checkpoint = ""
        if stack.checkpoints and phase in stack.checkpoints:
            checkpoint = str(stack.checkpoints[phase])
        meta: dict[str, Any] = {
            "rescore_mode": "historical_top15_union",
            "historical_candidate_mask": [int(x) for x in candidate_mask],
            "n_candidates": int(candidate_mask.sum()),
            "candidate_coverage": coverage,
            "phase": phase,
            "selector_arch": str(getattr(assist, "arch", "unknown")),
            "pool_topk": int(getattr(assist, "pool_topk", 15)),
            "checkpoint": checkpoint,
            "training_validity": "unknown",
            "score_source": (
                "softmax over deployed selector logits restricted to the "
                "historical Top-15 union candidate pool"
            ),
            "base_full_pool_probs": self._base_full_pool_probs(assist, legal),
            "base_full_pool_probs_source": (
                "v12 base blend only; NOT selector scores, not a full-pool "
                "rescore of v29np"
            ),
        }
        pred = Prediction(
            candidate_ids=tuple(kept_ids),
            scores=tuple(float(p) for p in probs),
            ranking=tuple(range(1, len(kept_ids) + 1)),
            latency_ms=latency_ms,
            candidate_policy=HISTORICAL_CANDIDATE_POLICY,
            score_kind="prob",
            meta=meta,
        )
        # Contract self-check: no mass may leak outside the task's legal mask.
        vector = to_prob_vector(pred, hero_ids, legal_mask=legal)
        if not np.isfinite(vector).all():
            raise BaselineUnavailable("non-finite probability vector")
        return pred
