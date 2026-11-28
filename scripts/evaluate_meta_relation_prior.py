"""Combine Camp hero-relation priors with 91m daily meta on v12.

Relation weights come from ``reports/camp_relation_prior.json`` (September
tuning).  This script tunes only the two blend strengths jointly on September
and evaluates October once:

    pick logits += rel_alpha * relation_pick + meta_alpha * meta
    ban2 logits += rel_alpha_ban * relation_ban + meta_alpha * meta

The 91m prior is as-of-date (strictly before the game day).  The Camp relation
snapshot is current (2026-11-07), so October remains a development test.
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from evaluate_oct_holdout import build_table, load_data, metrics, seq_logits  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402
from evaluate_camp_relation_prior import (  # noqa: E402
    ban_relation_prior,
    load_relation_matrices,
    phase_blend,
    relation_prior,
)
from evaluate_91m_meta_prior import (  # noqa: E402
    feature_prior,
    load_daily,
    rolling_zscores,
)
import train_bc_seq as seq  # noqa: E402

PHASES_PICK = (1, 3)
PHASES_BAN = (2,)


def apply_combined(logits: torch.Tensor, relation: torch.Tensor, meta: torch.Tensor, data: dict,
                   phases: tuple[int, ...], rel_alpha: float, meta_alpha: float) -> torch.Tensor:
    ph = torch.as_tensor(data["phases"], dtype=torch.long)
    mask = torch.zeros_like(ph, dtype=torch.bool)
    for p in phases:
        mask |= ph == p
    m = mask.unsqueeze(1)
    return logits + torch.where(
        m,
        rel_alpha * relation + meta_alpha * meta,
        torch.zeros_like(meta),
    )


def paired_top3(base_logits, after_logits, data, n_boot: int = 2000) -> dict:
    actions = data["actions"]

    def hits(x):
        rank = x.argsort(dim=-1, descending=True)
        return ((rank == actions.unsqueeze(1)).float().argmax(dim=1) + 1 <= 3).float()

    diff = (hits(after_logits) - hits(base_logits)).numpy()
    rng = np.random.default_rng(0)
    boots = np.asarray([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    return {
        "delta_top3": float(diff.mean()),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--relations", type=Path, default=Path("data/processed/camp_hero_relations_ui.jsonl"))
    ap.add_argument("--daily", type=Path, default=Path("data/processed/91m/hero_daily.parquet"))
    ap.add_argument("--seq", type=Path, default=Path("runs/bc_seq_v12a42/policy_seq.pt"))
    ap.add_argument("--seq2", type=Path, default=Path("runs/bc_seq_v12a43/policy_seq.pt"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--ppo", type=Path, default=Path("runs/agent_kpl_v12_patch/policy_ppo.pt"))
    ap.add_argument("--patch-descriptors", type=Path, default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--out", type=Path, default=Path("reports/meta_relation_prior.json"))
    ap.add_argument("--control-shuffles", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(1)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    games = games.sort_values(["match_id", "game_no"])
    sep = games[(games["date"] >= "2026-09-01") & (games["date"] < "2026-10-01")].copy()
    oct_ = games[(games["date"] >= "2026-10-01") & (games["date"] < "2026-11-01")].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(
        int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]
    )
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    table = build_table(games, "2026-10-01", 42, heroes, hero_ids, args.meta)
    lineups_map, player_vocab, player_pool, form_map = seq.build_player_context(
        args.raw_games, table, "2026-07-01"
    )
    patch_desc = seq.load_patch_descriptors(args.patch_descriptors)
    sep_data, _ = load_data(sep, table, 20, lineups_map, player_vocab, player_pool, form_map, patch_descriptors=patch_desc)
    oct_data, _ = load_data(oct_, table, 20, lineups_map, player_vocab, player_pool, form_map, patch_descriptors=patch_desc)

    ppo = DraftPolicy.load(args.ppo)
    models = [SeqDraftPolicy.load(args.seq), SeqDraftPolicy.load(args.seq2)]

    def base(data):
        ls = sum(seq_logits(m, data) for m in models) / len(models)
        return phase_blend(ppo_logits_for(ppo, data), ls, data)

    sep_base, oct_base = base(sep_data), base(oct_data)
    counter, duo, trio, rel_stats = load_relation_matrices(args.relations, table.hero_ids, name_to_id)
    sep_rel_pick = relation_prior(sep_data, counter, duo, trio, 0.5, 0.0)
    oct_rel_pick = relation_prior(oct_data, counter, duo, trio, 0.5, 0.0)
    sep_rel_ban = ban_relation_prior(sep_data, counter, duo, 1.0)
    oct_rel_ban = ban_relation_prior(oct_data, counter, duo, 1.0)

    all_dates = sorted(
        set(pd.to_datetime(sep_data["dates"]).normalize())
        | set(pd.to_datetime(oct_data["dates"]).normalize())
    )
    daily = load_daily(args.daily)
    feats_30 = rolling_zscores(daily, all_dates, 30, table.hero_ids)
    meta_names = ["evt_win_30d", "evt_pick_30d", "evt_ban_30d"]
    sep_meta = feature_prior(sep_data, feats_30, meta_names)
    oct_meta = feature_prior(oct_data, feats_30, meta_names)

    rows = []
    best = None
    rel_pick, rel_ban = 0.16, 0.08
    for meta_pick in np.round(np.arange(0.0, 0.81, 0.08), 2):
        for meta_ban in np.round(np.arange(0.0, 0.81, 0.08), 2):
            logits = apply_combined(
                apply_combined(sep_base, sep_rel_pick, sep_meta, sep_data, PHASES_PICK, rel_pick, meta_pick),
                sep_rel_ban, sep_meta, sep_data, PHASES_BAN, rel_ban, meta_ban,
            )
            m = metrics(logits, sep_data)["overall"]
            row = {
                "rel_pick": rel_pick,
                "rel_ban": rel_ban,
                "meta_pick": float(meta_pick),
                "meta_ban": float(meta_ban),
                "sep_top1": m["top1"],
                "sep_top3": m["top3"],
            }
            rows.append(row)
            if best is None or (m["top3"], m["top1"]) > (best["sep_top3"], best["sep_top1"]):
                best = row

    oct_logits = apply_combined(
        apply_combined(oct_base, oct_rel_pick, oct_meta, oct_data, PHASES_PICK, rel_pick, best["meta_pick"]),
        oct_rel_ban, oct_meta, oct_data, PHASES_BAN, rel_ban, best["meta_ban"],
    )
    base_oct = metrics(oct_base, oct_data)
    after_oct = metrics(oct_logits, oct_data)
    result = {
        "relations": str(args.relations),
        "daily": str(args.daily),
        "relation_stats": rel_stats,
        "tune_month": "2026-09",
        "test_month": "2026-10",
        "caveat": "relation snapshot 2026-11-07; October developmental; meta is as-of-date",
        "sep_base": metrics(sep_base, sep_data)["overall"],
        "sep_after": metrics(
            apply_combined(
                apply_combined(sep_base, sep_rel_pick, sep_meta, sep_data, PHASES_PICK, rel_pick, best["meta_pick"]),
                sep_rel_ban, sep_meta, sep_data, PHASES_BAN, rel_ban, best["meta_ban"],
            ),
            sep_data,
        )["overall"],
        "oct_base": base_oct["overall"],
        "oct_after": after_oct["overall"],
        "oct_after_pick": after_oct["pick"],
        "oct_after_ban": after_oct["ban"],
        "best": best,
        "paired_top3": paired_top3(oct_base, oct_logits, oct_data),
        "grid": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("sep_base", "sep_after", "oct_base", "oct_after", "best", "paired_top3")}, ensure_ascii=False, indent=2))
    print(f"[meta-relation] wrote {args.out}")


if __name__ == "__main__":
    main()
