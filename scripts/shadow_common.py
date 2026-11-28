"""Shared helpers for frozen-agent shadow evaluation."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.data.dapan import load_dapan_prior  # noqa: E402
from kplbp.env.draft import ROLE_NAMES, DraftObservation, DraftState, HeroTable, apply_meta_override  # noqa: E402
from kplbp.paths import HEROES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy, PhaseBlendedPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import SeqBlendRuntime  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = PROJECT_ROOT / "data" / "models" / "feature_spec_full.json"
DEFAULT_HEROES = HEROES_PARQUET

CODE_FILES = [
    "src/kplbp/env/draft.py",
    "src/kplbp/rl/policy.py",
    "scripts/shadow_common.py",
    "scripts/freeze_agent.py",
    "scripts/score_shadow.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(payload: dict) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def code_hashes() -> dict[str, str]:
    out = {}
    for rel in CODE_FILES:
        path = PROJECT_ROOT / rel
        if path.exists():
            out[rel] = sha256_file(path)
    return out


def hero_ids_from_spec(path: Path = DEFAULT_SPEC) -> list[int]:
    return sorted(int(h) for h in json.loads(path.read_text(encoding="utf-8"))["hero_ids"])


def load_table(
    heroes_path: Path = DEFAULT_HEROES,
    dapan_path: Path | None = None,
    dapan_segment: str = "match",
    dapan_weight: float = 0.4,
    meta_path: Path | None = None,
) -> HeroTable:
    heroes = pd.read_parquet(heroes_path)
    hero_ids = hero_ids_from_spec()
    if dapan_path is not None:
        dapan = load_dapan_prior(dapan_path)
        table = HeroTable.from_records(
            heroes.to_dict("records"),
            hero_ids,
            dapan=dapan,
            dapan_segment=dapan_segment,
            dapan_weight=dapan_weight,
        )
    else:
        table = HeroTable.from_frame(heroes, hero_ids)
    if meta_path is not None and Path(meta_path).exists():
        apply_meta_override(table, Path(meta_path))
    return table


def load_seq_runtime(
    ppo_path: Path,
    seq_path: Path,
    table: HeroTable,
    seq_weights: tuple[float, ...],
    temperature: float,
    seq2_path: Path | None = None,
) -> SeqBlendRuntime:
    ppo = DraftPolicy.load(ppo_path)
    seq = SeqDraftPolicy.load(seq_path)
    seq2 = SeqDraftPolicy.load(seq2_path) if seq2_path is not None and seq2_path.exists() else None
    if ppo.config.n_heroes != table.n_heroes or seq.config.n_heroes != table.n_heroes:
        raise SystemExit("sequence runtime hero-space mismatch")
    return SeqBlendRuntime(
        ppo=ppo, seq=seq, table=table,
        seq_weights=tuple(seq_weights), temperature=temperature, seq2=seq2,
    )


def apply_lineup_context(runtime: SeqBlendRuntime, context: dict | None) -> None:
    """Attach frozen lineup/patch context to a sequence runtime."""
    if not context or runtime is None:
        return
    runtime.blue_ids = torch.tensor(context["blue_ids"], dtype=torch.long)
    runtime.blue_roles = torch.tensor(context["blue_roles"], dtype=torch.long)
    runtime.red_ids = torch.tensor(context["red_ids"], dtype=torch.long)
    runtime.red_roles = torch.tensor(context["red_roles"], dtype=torch.long)
    if context.get("player_pool") is not None:
        runtime.player_pool = torch.tensor(context["player_pool"], dtype=torch.float32)
    if context.get("patch_descriptor") is not None:
        runtime.patch_descriptor = torch.tensor(context["patch_descriptor"], dtype=torch.float32)


def load_agent(
    ppo_path: Path,
    bc_path: Path,
    phase_weights: list[float],
    temperature: float,
) -> PhaseBlendedPolicy:
    ppo = DraftPolicy.load(ppo_path)
    bc = DraftPolicy.load(bc_path)
    if ppo.config.n_heroes != bc.config.n_heroes:
        raise SystemExit("PPO/BC hero-space mismatch")
    policy = PhaseBlendedPolicy(ppo, bc, phase_weights, temperature)
    policy.eval()
    return policy


def hero_info(table: HeroTable, hero_id: int) -> dict:
    i = table.hero_ids.index(int(hero_id))
    role = ROLE_NAMES[int(np.argmax(table.role_onehot[i]))]
    return {"hero_id": int(hero_id), "hero": table.names[i], "role": role}


def topk(policy: PhaseBlendedPolicy, obs: DraftObservation, table: HeroTable, k: int | None = 3) -> list[dict]:
    hf, gf, mask = DraftPolicy._to_tensors([obs])
    with torch.no_grad():
        logits, _ = policy.forward(hf, gf, mask)
    probs = F.softmax(logits, dim=-1)[0].numpy()
    order = np.argsort(-probs)
    out = []
    for pos in order:
        if not mask[0, pos]:
            continue
        info = hero_info(table, table.hero_ids[int(pos)])
        info["prob"] = float(probs[int(pos)])
        out.append(info)
        if k is not None and len(out) >= k:
            break
    return out


def rank_of(top: list[dict], hero_id: int) -> int | None:
    for i, item in enumerate(top, start=1):
        if int(item["hero_id"]) == int(hero_id):
            return i
    return None
