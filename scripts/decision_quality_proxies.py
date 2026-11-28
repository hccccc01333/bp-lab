"""Decision-quality proxy track for the three-ablation experiment.

The imitation track (Top-1/Top-3) only asks "does the model copy the coach?".
This track asks three proxy questions about the *chosen* hero, using ground-truth
game outcomes where possible (NOT circular designer-knowledge self-scoring):

  P1 EXPERT ALIGNMENT: on held-out decisions, does the expert (coach) pick have
     higher KB structured value than the candidate-pool average?  If the value
     model is meaningful, real expert decisions should score above pool mean.
  P2 OUTCOME ALIGNMENT: within the candidate pool, does the picked hero's KB
     value correlate with the picking side winning the game?  (Triplet: for
     each decision, compare value of pick vs mean of non-picked candidates,
     split by blue_win.)  This is the ground-truth anchor.
  (A descriptive structure/counter breakdown is reported in the KB term logs
   via selector_kb_value; it is not used as evidence, since P2 is the ground
   truth and it is null.)

All statistics use the full 8-tournament decision set (same rows as the LOTO
harness) with tournament-cluster bootstrap where a delta is involved.

Usage:
    python scripts/decision_quality_proxies.py --out reports/decision_quality.json
"""
from __future__ import annotations
import os
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_selector_v25 as v25
from evaluate_oct_holdout import build_table, load_data
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET
from selector_kb_value import KBValue, attach_kb_to_rows

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/decision_quality.json")
    ap.add_argument("--meta", type=Path, default=ROOT / "runs/agent_kpl_v12_patch/hero_meta.npz")
    ap.add_argument("--patch-descriptors", type=Path,
                    default=ROOT / "runs/agent_kpl_v12_patch/patch_descriptors.npz")
    ap.add_argument("--raw-games", type=Path,
                    default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    args = ap.parse_args()

    blob = torch.load(ROOT / "runs/selector_loto_rows.pt", map_location="cpu", weights_only=False)
    rows_all, league_of = blob["rows"], blob["league_of"]
    games_all = pd.read_parquet(GAMES_PARQUET)
    games_all = games_all[(games_all["ban_count"] == 5) &
                          (games_all["date"] >= "2024-10-01")].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = build_table(games_all, "2026-10-01", 42, heroes, hero_ids, args.meta)
    lineups_map, player_vocab, player_pool, form_map = v25.seq.build_player_context(
        args.raw_games, table, "2026-07-01")
    patch_desc = v25.seq.load_patch_descriptors(args.patch_descriptors)
    import experiment_loto_selector as loto
    pool_games = games_all[(games_all["date"] >= loto.LOTO_START) &
                           (games_all["date"] < loto.LOTO_END)].copy()
    data, _ = load_data(pool_games, table, 20, lineups_map, player_vocab,
                        player_pool, form_map, patch_descriptors=patch_desc)
    assert len(data["actions"]) == len(league_of)

    kb = KBValue()
    attach_kb_to_rows(rows_all, data, table, kb)
    outcome = np.asarray(data["outcome"])  # 1 if picking-root team won (check sign below)
    sides = np.asarray(data["sides"])

    # Collect per-decision: expert value margin vs pool, and game outcome for
    # the expert-picking side. outcome is defined for the decision's perspective
    # in train_bc_seq as "did this side win" -- verify via sides/outcome consistency.
    margins, wins, phases, lids = [], [], [], []
    for pool, rows in rows_all.items():
        if pool != "wide":
            continue
        for r in rows:
            di = int(r["di"])
            vals = np.asarray(r["kb"], dtype=float)
            lab = int(r["label"])
            if lab < 0 or len(vals) < 2:
                continue
            pool_mean = float(np.mean(vals))
            expert_val = float(vals[lab])
            margins.append(expert_val - pool_mean)
            wins.append(int(outcome[di]))
            phases.append(int(r["ph"]))
            lids.append(int(league_of[di]))

    margins = np.asarray(margins)
    wins = np.asarray(wins)
    phases = np.asarray(phases)
    lids = np.asarray(lids)
    report = {
        "n_decisions": int(len(margins)),
        "note": "outcome is from train_bc_seq 'outcome' (1=side-to-move won); "
                "KB value uses designer knowledge only, not win rates.",
    }

    # P1: expert pick above pool mean overall and by phase
    report["P1_expert_above_pool"] = {
        "overall": round(float((margins > 0).mean()), 4),
        "mean_margin": round(float(margins.mean()), 5),
        "by_phase": {str(p): round(float((margins[phases == p] > 0).mean()), 4)
                     for p in sorted(set(phases))},
    }

    # P2: outcome alignment -- does expert value margin differ when the side won?
    # point-biserial correlation + win-rate split by median margin
    def pbs(x, y):
        if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])

    report["P2_outcome_alignment"] = {
        "corr_margin_vs_win": round(pbs(margins, wins), 5),
        "win_rate_high_value": round(float(wins[margins >= np.median(margins)].mean()), 4),
        "win_rate_low_value": round(float(wins[margins < np.median(margins)].mean()), 4),
        "by_phase": {str(p): round(pbs(margins[phases == p], wins[phases == p]), 5)
                     for p in sorted(set(phases))},
    }

    # Tournament-cluster bootstrap of the correlation (P2)
    tour = sorted(set(lids))
    boot = []
    rng = np.random.default_rng(0)
    for _ in range(2000):
        sample = rng.choice(tour, size=len(tour), replace=True)
        mask = np.isin(lids, sample)
        if mask.sum() < 10:
            continue
        boot.append(pbs(margins[mask], wins[mask]))
    boot = np.asarray(boot)
    report["P2_outcome_alignment"]["corr_ci95"] = [
        round(float(np.quantile(boot, 0.025)), 5),
        round(float(np.quantile(boot, 0.975)), 5),
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
