"""Freeze the BP agent and its first-ban predictions before a match.

Creates ``runs/shadow/<match_id>/sealed.json`` with:

* SHA256 of the PPO/BC checkpoints and hero table;
* source-code hashes and timestamp;
* the agent's blue-side first-ban Top-3;
* a conditional red-side first-ban Top-3 for every possible blue first ban.

After the match, ``score_shadow.py`` verifies the seal and scores the real BP.

Usage:
    python scripts/freeze_agent.py --match-id 20261108_AG_vs_WB \
        --blue-team "成都AG超玩会" --red-team "北京WB"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import DraftState  # noqa: E402
from kplbp.paths import RUNS_DIR  # noqa: E402
from train_bc_seq import build_player_context, load_patch_descriptors  # noqa: E402
from shadow_common import (  # noqa: E402
    apply_lineup_context,
    canonical_hash,
    code_hashes,
    hero_info,
    load_agent,
    load_seq_runtime,
    load_table,
    sha256_file,
    topk,
)

DEFAULT_PPO = RUNS_DIR / "agent_kpl_v12_full" / "policy_ppo.pt"
DEFAULT_BC = RUNS_DIR / "bc_kpl_v3" / "policy_bc.pt"
DEFAULT_SEQ = RUNS_DIR / "agent_kpl_v12_full" / "policy_seq.pt"
DEFAULT_SEQ2 = RUNS_DIR / "agent_kpl_v12_full" / "policy_seq_s43.pt"
DEFAULT_META = RUNS_DIR / "agent_kpl_v12_full" / "hero_meta.npz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--blue-team", default=None)
    parser.add_argument("--red-team", default=None)
    parser.add_argument("--match-date", default=None)
    parser.add_argument("--notes", default=None)
    parser.add_argument("--ppo", type=Path, default=DEFAULT_PPO)
    parser.add_argument("--bc", type=Path, default=DEFAULT_BC)
    parser.add_argument("--weights", default="1.0,0.7,1.0,0.5")
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--seq", type=Path, default=DEFAULT_SEQ)
    parser.add_argument("--seq2", type=Path, default=DEFAULT_SEQ2)
    parser.add_argument("--seq-weights", default="0.9,0.9,1.0,0.6")
    parser.add_argument("--seq-temperature", type=float, default=0.85)
    parser.add_argument("--hero-meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--raw-games", type=Path, default=None)
    parser.add_argument("--player-pool-cutoff", default="2026-07-01")
    parser.add_argument("--patch-descriptors", type=Path, default=Path("data/processed/patch_descriptors.npz"))
    parser.add_argument("--blue-lineup", default="", help="comma-separated blue players")
    parser.add_argument("--red-lineup", default="", help="comma-separated red players")
    parser.add_argument("--bo", type=int, default=1)
    parser.add_argument("--game-index", type=int, default=1)
    parser.add_argument("--series-score-blue", type=int, default=0)
    parser.add_argument("--series-score-red", type=int, default=0)
    parser.add_argument("--fearless", action="store_true", help="enable series-wide used pools")
    parser.add_argument("--blue-used", default="", help="comma-separated heroes already picked by the blue team")
    parser.add_argument("--red-used", default="", help="comma-separated heroes already picked by the red team")
    parser.add_argument("--dapan", type=Path, default=None, help="optional dapan prior for deployment")
    parser.add_argument("--dapan-segment", choices=["all", "peak", "top", "match"], default="match")
    parser.add_argument("--dapan-weight", type=float, default=0.4)
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR / "shadow")
    parser.add_argument("--no-red-tree", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    weights = [float(x) for x in args.weights.split(",")]
    out_dir = args.out_dir / args.match_id
    sealed_path = out_dir / "sealed.json"
    if sealed_path.exists() and not args.force:
        raise SystemExit(f"{sealed_path} exists; use --force to overwrite")

    table = load_table(
        dapan_path=args.dapan,
        dapan_segment=args.dapan_segment,
        dapan_weight=args.dapan_weight,
        meta_path=args.hero_meta,
    )
    runtime = None
    policy = None
    seq_weights = [float(x) for x in args.seq_weights.split(",")]
    if args.seq.exists():
        runtime = load_seq_runtime(
            args.ppo, args.seq, table, seq_weights, args.seq_temperature,
            seq2_path=args.seq2 if args.seq2.exists() else None,
        )
    else:
        policy = load_agent(args.ppo, args.bc, weights, args.temperature)

    lineup_context = None
    if runtime is not None and args.raw_games is not None:
        lineups, vocab, pool, _ = build_player_context(
            args.raw_games, table, args.player_pool_cutoff
        )
        role_map = {}
        for teams in lineups.values():
            for lineup in teams.values():
                for name, role in lineup:
                    role_map.setdefault(name, int(role))

        def split_names(text: str) -> list[str]:
            return [x for x in re.split(r"[,，\s]+", text.strip()) if x][:5]

        blue_names = split_names(args.blue_lineup)
        red_names = split_names(args.red_lineup)
        if not blue_names or not red_names:
            teams = list(next(reversed(lineups.values())).values())
            if len(teams) >= 2:
                blue_names = blue_names or [n for n, _ in teams[0]]
                red_names = red_names or [n for n, _ in teams[1]]
        if len(blue_names) != 5 or len(red_names) != 5:
            raise SystemExit("freeze v12 needs --blue-lineup and --red-lineup (5 names each)")
        missing = [n for n in blue_names + red_names if n not in vocab]
        if missing:
            raise SystemExit(f"unknown player(s): {missing}")

        blue_ids = [vocab[n] for n in blue_names]
        red_ids = [vocab[n] for n in red_names]
        lineup_context = {
            "blue": blue_names,
            "red": red_names,
            "blue_ids": blue_ids,
            "red_ids": red_ids,
            "blue_roles": [role_map.get(n, i) for i, n in enumerate(blue_names)],
            "red_roles": [role_map.get(n, i) for i, n in enumerate(red_names)],
            "player_pool": pool.tolist(),
        }
        if args.patch_descriptors is not None:
            desc = load_patch_descriptors(args.patch_descriptors)
            lineup_context["patch_descriptor"] = desc["features"][-1].tolist()
        apply_lineup_context(runtime, lineup_context)
    if runtime is not None and runtime.seq.config.n_players > 0 and lineup_context is None:
        raise SystemExit("v12 freeze requires --raw-games and 5+5 --blue-lineup/--red-lineup")

    def resolve_used(text: str) -> set[int]:
        if not text.strip():
            return set()
        name_to_id = {str(n): int(h) for h, n in zip(table.hero_ids, table.names)}
        id_set = set(int(h) for h in table.hero_ids)
        out = set()
        for part in re.split(r"[,，\s]+", text.strip()):
            if not part:
                continue
            if part.isdigit() and int(part) in id_set:
                out.add(int(part))
            elif part in name_to_id:
                out.add(name_to_id[part])
            else:
                raise SystemExit(f"unknown hero in used pool: {part}")
        return out

    blue_used = resolve_used(args.blue_used)
    red_used = resolve_used(args.red_used)
    state_kwargs = dict(
        hero_table=table, rules_ban_count=5, fearless=args.fearless,
        sequence_template="kpl", bo=args.bo, game_index=args.game_index,
        series_score_blue=args.series_score_blue, series_score_red=args.series_score_red,
        blue_used=set(blue_used), red_used=set(red_used),
    )

    def predict(state):
        return runtime.topk(state, k=3) if runtime is not None else topk(policy, state.observe(), table, k=3)

    state = DraftState(**state_kwargs)
    blue_first = predict(state)

    red_tree: dict[str, list[dict]] = {}
    if not args.no_red_tree:
        for hid in table.hero_ids:
            branch = DraftState(**state_kwargs)
            branch.apply_hero_id(int(hid))
            red_tree[str(int(hid))] = predict(branch)

    payload = {
        "schema": "kpl-bp-shadow-v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "match": {
            "match_id": args.match_id,
            "blue_team": args.blue_team,
            "red_team": args.red_team,
            "match_date": args.match_date,
            "notes": args.notes,
        },
        "rules": {
            "ban_count": 5, "sequence": "kpl", "bo": args.bo,
            "game_index": args.game_index, "fearless": bool(args.fearless),
            "series_score_blue": args.series_score_blue,
            "series_score_red": args.series_score_red,
            "blue_used": sorted(int(h) for h in blue_used),
            "red_used": sorted(int(h) for h in red_used),
        },
        "model": {
            "ppo": str(args.ppo),
            "ppo_sha256": sha256_file(args.ppo),
            "bc": str(args.bc),
            "bc_sha256": sha256_file(args.bc),
            "phase_weights": weights,
            "temperature": args.temperature,
            "seq": (
                {
                    "path": str(args.seq),
                    "sha256": sha256_file(args.seq),
                    "seq2": str(args.seq2) if args.seq2.exists() else None,
                    "seq2_sha256": sha256_file(args.seq2) if args.seq2.exists() else None,
                    "weights": seq_weights,
                    "temperature": args.seq_temperature,
                }
                if runtime is not None
                else None
            ),
            "hero_meta": str(args.hero_meta) if args.hero_meta.exists() else None,
            "dapan": (
                {
                    "path": str(args.dapan),
                    "sha256": sha256_file(args.dapan),
                    "segment": args.dapan_segment,
                    "weight": args.dapan_weight,
                }
                if args.dapan is not None
                else None
            ),
        },
        "hero_table": {
            "n_heroes": table.n_heroes,
            "sha256": canonical_hash(
                {
                    "hero_ids": [int(h) for h in table.hero_ids],
                    "meta_pick": [float(x) for x in table.meta_pick_rate],
                    "meta_ban": [float(x) for x in table.meta_ban_rate],
                    "roles": [[float(x) for x in row] for row in table.role_onehot],
                }
            ),
        },
        "context": lineup_context,
        "code": {"sha256": code_hashes()},
        "predictions": {
            "blue_first_ban": blue_first,
            "red_first_ban_after": red_tree,
        },
    }
    payload["sealed_sha256"] = canonical_hash(payload)
    out_dir.mkdir(parents=True, exist_ok=True)
    sealed_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[freeze] match={args.match_id}")
    print(f"[freeze] sealed={sealed_path}")
    print(f"[freeze] sha256={payload['sealed_sha256']}")
    print("[freeze] blue first-ban Top-3:")
    for item in blue_first:
        print(f"  {item['hero']} ({item['role']})  {item['prob']:.3f}")
    print(f"[freeze] red conditional branches={len(red_tree)}")


if __name__ == "__main__":
    main()
