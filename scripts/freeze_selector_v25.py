"""Freeze the deployment ensemble for the v25 phase selectors.

Trains the winning configuration from the v25 ablation -- the exact v24
feature set on the base candidate pool (v12 top-5 union v9 top-5), two seeds
-- and saves both state dicts plus the normalisation constants the serve-time
runtime needs (the offline relation priors were z-scored across the whole
eval set; the constants approximate that online).

Outputs: runs/selector_v25_ens_ban.pt, runs/selector_v25_ens_pick.pt,
reports/selector_v25_ensemble.json
"""

from __future__ import annotations
import os

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
from evaluate_selector_v25 import (  # noqa: E402
    PHASE_SEED_OFFSET,
    build_rows_v25,
    selector_hits,
    train_model_v25,
)
from evaluate_oct_holdout import build_table, load_data  # noqa: E402
from evaluate_candidate_fusion import model_logits, phase_blend, topk_hits, zscore  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from train_bc_seq import build_player_context, load_patch_descriptors  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--train-start", default="2026-08-01")
    ap.add_argument("--train-end", default="2026-09-01")
    ap.add_argument("--val-start", default="2026-09-01")
    ap.add_argument("--val-end", default="2026-10-01")
    ap.add_argument("--test-start", default="2026-10-01")
    ap.add_argument("--test-end", default="2026-11-01")
    ap.add_argument("--out-prefix", type=Path, default=Path("runs/selector_v25_ens"))
    ap.add_argument("--report", type=Path, default=Path("reports/selector_v25_ensemble.json"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    blob = torch.load(args.cache, map_location="cpu", weights_only=False)
    logits12, logits9 = blob["logits12"], blob["logits9"]
    rel, banrel, meta = blob["rel"], blob["banrel"], blob["meta"]

    # dataset-level normalisation constants for serve time
    def norm(t):
        x = t.numpy().astype(np.float64)
        return {"mean": float(x.mean()), "std": float(x.std() + 1e-6)}

    norms = {
        "rel": norm(torch.cat(list(rel.values()))),
        "banrel": norm(torch.cat(list(banrel.values()))),
    }

    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    games = games.sort_values(["match_id", "game_no"])
    splits = {
        "train": games[(games["date"] >= args.train_start) & (games["date"] < args.train_end)].copy(),
        "val": games[(games["date"] >= args.val_start) & (games["date"] < args.val_end)].copy(),
        "test": games[(games["date"] >= args.test_start) & (games["date"] < args.test_end)].copy(),
    }
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = build_table(games, "2026-10-01", 42, heroes, hero_ids, Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    raw_games = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    lineups_map, player_vocab, player_pool, form_map = build_player_context(raw_games, table, "2026-07-01")
    patch_desc = load_patch_descriptors(Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    data = {k: load_data(v, table, 20, lineups_map, player_vocab, player_pool, form_map, patch_descriptors=patch_desc)[0] for k, v in splits.items()}
    print("[data] " + " ".join(f"{k}={len(v['actions'])}" for k, v in data.items()), flush=True)

    ranked = np.load(Path("data/processed/camp_ranked_meta.npz"))
    pos = {int(h): i for i, h in enumerate(ranked["hero_ids"])}
    camp_ban_v = np.full(len(table.hero_ids), -3.0, dtype=float)
    camp_pick_v = np.full(len(table.hero_ids), -3.0, dtype=float)
    for i, h in enumerate(table.hero_ids):
        j = pos.get(int(h))
        if j is not None:
            camp_ban_v[i] = float(ranked["ban_log_odds"][j])
            camp_pick_v[i] = float(ranked["pick_log_odds"][j])

    report = {"norms": norms, "phases": {}}
    for phase, ps in PHASES.items():
        rows_by_split = {}
        for k in data:
            d = data[k]
            cb = torch.as_tensor(camp_ban_v, dtype=torch.float32).unsqueeze(0).expand(len(d["actions"]), -1)
            cp = torch.as_tensor(camp_pick_v, dtype=torch.float32).unsqueeze(0).expand(len(d["actions"]), -1)
            rows = build_rows_v25(
                logits12[k], logits9[k], d, meta[k], rel[k], banrel[k], cb, cp,
                prior_sets=[], hits_a=[dict() for _ in d["actions"]], hits_b=[dict() for _ in d["actions"]],
                table=table, pool="base", use_priors=True, use_player=True, use_freq=False,
            )
            rows_by_split[k] = [r for r, p in zip(rows, d["phases"]) if int(p) in ps]

        models, state_dicts, per_seed = [], [], []
        for sd in args.seeds:
            torch.manual_seed(sd * 100 + PHASE_SEED_OFFSET[phase])
            model = train_model_v25(rows_by_split["train"], rows_by_split["val"])
            v1, v3 = selector_hits(model, rows_by_split["val"])
            h1, h3 = selector_hits(model, rows_by_split["test"])
            models.append(model)
            state_dicts.append(copy.deepcopy(model.state_dict()))
            per_seed.append({"seed": sd, "val_top3": float(v3.mean()), "test_top3": float(h3.mean())})
            print(f"[{phase}] seed {sd}: val {v3.mean():.4f} test {h3.mean():.4f}", flush=True)

        e1, e3 = [], []
        te = rows_by_split["test"]
        with torch.no_grad():
            for x, _y, cand, expert in te:
                s = torch.stack([m(x) for m in models]).mean(0)
                order = s.argsort(descending=True)
                e1.append(int(cand[int(order[0])] == expert))
                e3.append(int(expert in [cand[int(j)] for j in order[:3]]))
        ens1, ens3 = float(np.mean(e1)), float(np.mean(e3))

        te_mask = torch.as_tensor([int(p) in ps for p in data["test"]["phases"]])
        b1 = topk_hits(logits12["test"][te_mask], data["test"]["actions"][te_mask], 1).float().mean().item()
        b3 = topk_hits(logits12["test"][te_mask], data["test"]["actions"][te_mask], 3).float().mean().item()
        report["phases"][phase] = {"base_top1": b1, "base_top3": b3, "seeds": per_seed,
                                   "ens_top1": ens1, "ens_top3": ens3}
        out = f"{args.out_prefix}_{phase}.pt"
        torch.save({
            "state_dicts": state_dicts, "input_dim": te[0][0].shape[1],
            "phase": phase, "variant": "base_nofreq", "pool": "base",
            "use_priors": True, "use_player": True, "use_freq": False,
            "norms": norms,
            "v9_dirs": ["runs/bc_seq_v9a42", "runs/bc_seq_v9a43"],
            "v12_dirs": ["runs/bc_seq_v12a42", "runs/bc_seq_v12a43"],
            "v12_ppo": "runs/agent_kpl_v12_patch/policy_ppo.pt",
            "seeds": per_seed, "ens_top3": ens3,
        }, out)
        print(f"[save] {out} ens_top3={ens3:.4f}", flush=True)

    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["phases"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
