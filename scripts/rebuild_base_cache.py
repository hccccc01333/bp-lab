"""Rebuild only logits12 (and rows) from an alternative upstream BC base.

Gap-2 prereg docs/upstream_base_intervention_prereg.md.  PPO, logits9, relation/meta
priors, hits and the hero table are reused from the frozen LOTO cache, so the two
arms differ only in the upstream seq-BC training objective.  Outputs never
overwrite the frozen cache.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v25 as v25  # noqa: E402
import evaluate_selector_v27 as v27  # noqa: E402
from evaluate_oct_holdout import build_table, load_data  # noqa: E402
from experiment_loto_selector import (  # noqa: E402
    CACHE, LOTO_END, LOTO_START, ROWS, TOURNAMENTS, ppo_logits_for,
)
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True, help="dir with policy_seq.pt")
    ap.add_argument("--base2", type=Path, required=True, help="second seed dir")
    ap.add_argument("--cache-out", type=Path, required=True)
    ap.add_argument("--rows-out", type=Path, required=True)
    ap.add_argument("--raw-games", type=Path, default=ROOT / "data/processed/_empty_prematch.jsonl")
    ap.add_argument("--meta", type=Path, default=ROOT / "runs/agent_kpl_v12_patch/hero_meta.npz")
    ap.add_argument("--patch-descriptors", type=Path,
                    default=ROOT / "runs/agent_kpl_v12_patch/patch_descriptors.npz")
    ap.add_argument("--v12-ppo", type=Path, default=ROOT / "runs/agent_kpl_v12_patch/policy_ppo.pt")
    ap.add_argument("--ranked-meta", type=Path, default=ROOT / "data/processed/camp_ranked_meta.npz")
    args = ap.parse_args()
    torch.set_num_threads(4)

    old = torch.load(CACHE, map_location="cpu", weights_only=False)
    blob = torch.load(ROWS, map_location="cpu", weights_only=False)
    games_all = pd.read_parquet(GAMES_PARQUET)
    games_all = games_all[(games_all["ban_count"] == 5) & (games_all["date"] >= "2024-10-01")].copy()
    games_all = games_all.sort_values(["match_id", "game_no"]).reset_index(drop=True)
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = build_table(games_all, "2026-10-01", 42, heroes, hero_ids, args.meta)
    lineups, vocab, pool, form = v25.seq.build_player_context(args.raw_games, table, "2026-07-01")
    patch_desc = v25.seq.load_patch_descriptors(args.patch_descriptors)
    pool_games = games_all[(games_all["date"] >= LOTO_START) & (games_all["date"] < LOTO_END)].copy()
    data, _ = load_data(pool_games, table, 20, lineups, vocab, pool, form, patch_descriptors=patch_desc)
    if len(data["actions"]) != len(blob["league_of"]):
        raise SystemExit("row cache / data length mismatch")

    ppo = DraftPolicy.load(args.v12_ppo)
    logits12 = v25.phase_blend(ppo_logits_for(ppo, data),
                               v25.model_logits([args.base, args.base2], data), data)
    rel, banrel, meta = old["rel"]["all"], old["banrel"]["all"], old["meta"]["all"]
    ph = torch.as_tensor(data["phases"], dtype=torch.long)

    def add_prior(logits, prior, phases_):
        m = torch.zeros_like(ph, dtype=torch.bool)
        for p in phases_:
            m |= ph == p
        return logits + 0.16 * torch.where(m.unsqueeze(1), prior, torch.zeros_like(prior))

    logits12 = add_prior(logits12, rel, (1, 3))
    logits12 = add_prior(logits12, banrel, (2,))
    logits12 = add_prior(logits12, meta, (1, 2, 3))
    new_cache = dict(old)
    new_cache["logits12"] = {"all": logits12}
    args_ns = argparse.Namespace(ranked_meta=args.ranked_meta)
    camp_ban, camp_pick = v27.camp_vectors(args_ns, table)
    fake = argparse.Namespace(sample_min_hits=2)
    rows_all = {p: v27.build_rows_for_pool(p, {"all": data}, table, new_cache,
                                           camp_ban, camp_pick, fake)["all"]
                for p in ("base", "wide")}
    new_blob = {"rows": rows_all, "league_of": blob["league_of"],
                "counts": blob.get("counts", {}), "tournaments": TOURNAMENTS}
    args.cache_out.parent.mkdir(parents=True, exist_ok=True)
    args.rows_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new_cache, args.cache_out)
    torch.save(new_blob, args.rows_out)
    print(f"wrote {args.cache_out} / {args.rows_out} ({len(rows_all['wide'])} rows)")


if __name__ == "__main__":
    main()
