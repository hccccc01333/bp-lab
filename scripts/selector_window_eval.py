"""Evaluate deployed selector configs on the full-history cache.

Companion to build_fullhist_cache.py. Uses v27's training/eval with the
v29np config (wide pool + composition + drop player), fixed test=2026-10.

Runs two arms:
  - deploy : cache=selector_v25_cache.pt,        train=2026-08..09 (short window)
  - full   : cache=selector_v25_cache_fullhist.pt, train=2024-10..2026-08

Usage: python scripts/selector_window_eval.py --seeds 42 43
"""
from __future__ import annotations
import os

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
# Run under .venv_llm's python (complete torch); append root site-packages for
# scipy/sklearn/lightgbm which venv_llm lacks. Do NOT prepend root torch.
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v27 as v27
from evaluate_selector_v28 import append_composition

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


def make_args(cache, train_start, train_end, seeds, epochs, patience):
    ap = argparse.ArgumentParser()
    # mirror v27 defaults
    ap.add_argument("--cache", type=Path, default=Path(cache))
    ap.add_argument("--v25-ban", type=Path, default=Path("runs/selector_v25_ens_ban.pt"))
    ap.add_argument("--v25-pick", type=Path, default=Path("runs/selector_v25_ens_pick.pt"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--patch-descriptors", type=Path, default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--train-start", default=train_start)
    ap.add_argument("--train-end", default=train_end)
    ap.add_argument("--val-start", default="2026-09-01")
    ap.add_argument("--val-end", default="2026-10-01")
    ap.add_argument("--test-start", default="2026-10-01")
    ap.add_argument("--test-end", default="2026-11-01")
    ap.add_argument("--pools", nargs="+", default=["wide"])
    ap.add_argument("--models", nargs="+", default=["mlp"])
    ap.add_argument("--seeds", type=int, nargs="+", default=seeds)
    ap.add_argument("--epochs", type=int, default=epochs)
    ap.add_argument("--patience", type=int, default=patience)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--lgb-estimators", type=int, default=400)
    ap.add_argument("--hn-rank", type=int, default=0)
    ap.add_argument("--sample-min-hits", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--out", type=Path, default=Path("reports/selector_window_eval.json"))
    return ap.parse_args([])


def run_arm(name, cache, train_start, train_end, seeds, epochs, patience, rows_cache,
            phases=("ban", "pick"), max_train=None):
    args = make_args(cache, train_start, train_end, seeds, epochs, patience)
    args.rows_cache = Path(rows_cache)
    torch.set_num_threads(4)
    data, table = v27.load_splits(args)
    blob = torch.load(cache, map_location="cpu", weights_only=False)
    camp_ban, camp_pick = v27.camp_vectors(args, table)
    rows_all = v27.build_rows_for_pool("wide", data, table, blob, camp_ban, camp_pick, args)
    out = {"train": f"{train_start}..{train_end}", "cache": cache, "phases": {}}
    for phase in phases:
        ps = PHASES[phase]
        rows = {k: [r for r in rows_all[k] if r["ph"] in ps] for k in ("train", "val", "test")}
        rows = {k: append_composition(v, data[k], table) for k, v in rows.items()}
        rows = {k: v27.drop_player(v, 6) for k, v in rows.items()}  # v29np: drop player
        tr, va, te = rows["train"], rows["val"], rows["test"]
        if max_train is not None and len(tr) > max_train:
            # time-stratified uniform subsample: rows are in chronological (di) order
            idx = np.linspace(0, len(tr) - 1, max_train).astype(int)
            tr = [tr[i] for i in idx]
            print(f"  [{name}/{phase}] subsampled train {len(rows['train'])} -> {len(tr)}", flush=True)
        arch = "attn" if phase == "ban" else "mlp"
        d_in = tr[0]["x"].shape[1]
        seed_scores = []
        for sd in seeds:
            torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase])
            np.random.seed(sd)
            m = v27.SetAttentionRanker(d_in) if arch == "attn" else v27.MaskedMLP(d_in)
            m = v27.fit_torch(m, tr, va, args)
            sc = v27.score_rows("torch", m, te)
            seed_scores.append(sc)
            h1, h3 = v27.rank_metrics(te, sc)
            print(f"  [{name}/{phase}] seed {sd} top1={h1.mean():.4f} top3={h3.mean():.4f}", flush=True)
        ens = [np.mean([s[i] for s in seed_scores], axis=0) for i in range(len(te))]
        e1, e3 = v27.rank_metrics(te, ens)
        out["phases"][phase] = {"arch": arch, "n_train": len(tr), "n_test": len(te),
                                "top1": float(e1.mean()), "top3": float(e3.mean()),
                                "_hits3": e3}
        print(f"  [{name}/{phase}] ENS top1={e1.mean():.4f} top3={e3.mean():.4f} n={len(tr)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--phases", nargs="+", default=["ban", "pick"], choices=["ban", "pick"])
    ap.add_argument("--arms", nargs="+", default=["deploy", "fullhist"], choices=["deploy", "fullhist"])
    ap.add_argument("--max-train", type=int, default=None,
                    help="time-stratified subsample cap on train rows (for O(n^2) attn)")
    args = ap.parse_args()
    torch.set_num_threads(4)
    arms = {
        "deploy": ("runs/selector_v25_cache.pt", "2026-08-01", "2026-09-01", "runs/_win_deploy_rows.pt"),
        "fullhist": ("runs/selector_v25_cache_fullhist.pt", "2024-10-01", "2026-08-01", "runs/_win_full_rows.pt"),
    }
    res = {}
    for name, (cache, ts, te, rc) in arms.items():
        if name not in args.arms:
            continue
        if not Path(cache).exists():
            print(f"[skip] {name}: no cache {cache}")
            continue
        print(f"\n=== arm {name} ===", flush=True)
        res[name] = run_arm(name, cache, ts, te, args.seeds, args.epochs,
                            args.patience, rc, args.phases, args.max_train)
    # paired comparison on identical test rows
    if "deploy" in res and "fullhist" in res:
        for ph in args.phases:
            if ph in res["deploy"]["phases"] and ph in res["fullhist"]["phases"]:
                a = res["deploy"]["phases"][ph]["_hits3"]
                b = res["fullhist"]["phases"][ph]["_hits3"]
                if len(a) == len(b):
                    res["paired_" + ph] = v27.paired_delta(a, b)
    for v in res.values():
        if isinstance(v, dict):
            for p in v.get("phases", {}).values():
                p.pop("_hits3", None)
    out = ROOT / f"reports/selector_window_eval_{'_'.join(args.arms)}_{'_'.join(args.phases)}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
