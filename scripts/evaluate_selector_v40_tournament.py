"""v40: tournament-level evaluation of the five selector configurations.

Protocol rationale: October and November belong to the *same* tournament
(2026 KPL 年度总决赛), so splitting by month puts the two halves of one event on
opposite sides.  This script instead trains on the three earlier 2026 tournaments
(春季赛 + 挑战者杯 + 夏季赛, ~26k decisions) and tests on the whole 年度总决赛
group stage (2026-10, 3,300 decisions).

Every configuration is retrained under that window, so the comparison answers one
question: **with 11x more training data, which feature set actually wins?**

Caveat: the frozen base models (v9/v12) were trained through 2026-10-27 and thus
saw the October games.  Absolute numbers are therefore optimistic; the comparison
between configurations is still fair because they share the same candidate pool.

Usage
-----
    python scripts/evaluate_selector_v40_tournament.py --seeds 42 43 44 45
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

import evaluate_selector_v27 as v27  # noqa: E402
import evaluate_selector_v35_teamstyle as v35  # noqa: E402
from evaluate_selector_v28 import append_composition  # noqa: E402
from evaluate_selector_v31_capabilities import append_capabilities, load_caps  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}

CONFIGS = [
    # name,     pool,  comp, player, caps mode, style
    ("v25",     "base", False, True,  None,     False),
    ("v29np",   "wide", True,  False, None,     False),
    ("v31raw",  "wide", True,  True,  "raw",    False),
    ("v35",     "wide", True,  True,  "raw",    True),
    ("v37oo",   "wide", True,  True,  "own_opp", False),
]


def build_rows(rows_all, data, table, caps, hist, rate, cfg, phase):
    name, pool, comp, player, caps_mode, style = cfg
    rows = {k: [r for r in rows_all[pool][k] if r["ph"] in PHASES[phase]]
            for k in ("train", "val", "test")}
    if comp:
        rows = {k: append_composition(v, data[k], table) for k, v in rows.items()}
    if not player:
        rows = {k: v27.drop_player(v, 6 if comp else 0) for k, v in rows.items()}
    if caps_mode:
        rows = {k: append_capabilities(v, data[k], table, caps, caps_mode) for k, v in rows.items()}
    if style:
        rows = {k: v35.append_team_style(v, data[k], table, caps, hist, rate)
                for k, v in rows.items()}
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--configs", nargs="+", default=[c[0] for c in CONFIGS])
    ap.add_argument("--save-prefix", type=Path, default=None)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v40_rows.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--out", type=Path, default=Path("reports/selector_v40_tournament.json"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--patch-descriptors", type=Path,
                    default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    ap.add_argument("--raw-games", type=Path,
                    default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--train-start", default="2026-01-01")
    ap.add_argument("--train-end", default="2026-09-01")
    ap.add_argument("--val-start", default="2026-09-01")
    ap.add_argument("--val-end", default="2026-10-01")
    ap.add_argument("--test-start", default="2026-10-01")
    ap.add_argument("--test-end", default="2026-11-01")
    args = ap.parse_args()

    torch.set_num_threads(4)
    data, table = v27.load_splits(args)
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"]
    caps, _ = load_caps(args.caps)
    games = pd.read_parquet("data/processed/games.parquet")
    hist, rate = v35.build_history(games)
    by_name = {c[0]: c for c in CONFIGS}
    report = {"protocol": "train 2026-01..09 / test 2026-10 (年度总决赛)", "seeds": args.seeds,
              "phases": {}}

    for phase in ("ban", "pick"):
        entry = {}
        test_rows = None
        for name in args.configs:
            cfg = by_name[name]
            rows = build_rows(rows_all, data, table, caps, hist, rate, cfg, phase)
            tr, va, te = rows["train"], rows["val"], rows["test"]
            test_rows = te
            arch = "attn" if phase == "ban" else "mlp"
            d_in = tr[0]["x"].shape[1]
            seed_scores, per_seed, state_dicts = [], [], []
            for sd in args.seeds:
                torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase])
                np.random.seed(sd)
                model = v27.SetAttentionRanker(d_in) if arch == "attn" else v27.MaskedMLP(d_in)
                model = v27.fit_torch(model, tr, va, args)
                _, v3 = v27.rank_metrics(va, v27.score_rows("torch", model, va))
                h1, h3 = v27.rank_metrics(te, v27.score_rows("torch", model, te))
                state_dicts.append(copy.deepcopy(model.state_dict()))
                per_seed.append({"seed": sd, "val_top3": float(v3.mean()),
                                 "test_top1": float(h1.mean()), "test_top3": float(h3.mean())})
                seed_scores.append([np.asarray(a, dtype=np.float64)
                                    for a in v27.score_rows("torch", model, te)])
                print(f"  [{phase}/{name}] seed {sd}: val {v3.mean():.4f} test3 {h3.mean():.4f}",
                      flush=True)
            ens = [np.mean([s[i] for s in seed_scores], axis=0) for i in range(len(te))]
            e1, e3 = v27.rank_metrics(te, ens)
            entry[name] = {"arch": arch, "input_dim": d_in, "n_train": len(tr),
                           "per_seed": per_seed,
                           "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()),
                           "_hits3": e3}
            print(f"  [{phase}/{name}] ENS top1 {e1.mean():.4f} top3 {e3.mean():.4f} "
                  f"(train n={len(tr)})", flush=True)
            if args.save_prefix is not None:
                out = Path(f"{args.save_prefix}_{name}_{phase}.pt")
                torch.save({"state_dicts": state_dicts, "input_dim": d_in, "arch": arch,
                            "config": name, "phase": phase, "seeds": per_seed,
                            "ensemble_top1": float(e1.mean()),
                            "ensemble_top3": float(e3.mean())}, out)
        # paired comparisons against the best config
        best = max(entry, key=lambda k: entry[k]["ens_top3"])
        best_hits = entry[best]["_hits3"]
        for name in entry:
            entry[name]["paired_vs_best"] = {
                "best": best,
                **v27.paired_delta(best_hits, entry[name]["_hits3"]),
            }
        for name in entry:
            entry[name].pop("_hits3", None)
        report["phases"][phase] = entry
        print(f"  [{phase}] best = {best} {entry[best]['ens_top3']:.4f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {args.out}")
    print("\n== headline (2026 年度总决赛 留出) ==")
    for phase in report["phases"]:
        for name, e in sorted(report["phases"][phase].items(),
                              key=lambda kv: -kv[1]["ens_top3"]):
            print(f"  {phase:4s} {name:7s} top1 {e['ens_top1']:.4f} top3 {e['ens_top3']:.4f} "
                  f"dim={e['input_dim']} n_train={e['n_train']}")


if __name__ == "__main__":
    main()
