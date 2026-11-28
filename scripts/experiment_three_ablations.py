"""Full-sample three-ablation BP decision experiment (LOTO protocol).

User's plan: BC baseline / BC + structured value / BC + structured value + search.
Evaluated on ALL 8 five-ban tournaments (842 series, ~34k decisions) with
tournament-level cluster bootstrap -- NOT a small Oct/Nov slice.

Ablations (all share the v29np backbone + frozen candidate pool/base logits):
  bc        : v29np selector (wide pool + composition, no player dims)
  bc_kb     : + 1 per-candidate designer-knowledge value column (KBValue)
  bc_kb_srch: + 1-ply opponent-reply minimax over the candidate pool at inference

The KB value uses ONLY designer knowledge (capability gaps + official counter /
partner edges), never historical win rates. The 542-skill xlsx is unavailable,
so no skill-effect term. Search is an approximation: the opponent's reply set is
approximated by the shared candidate pool of the same decision.

Protocol mirrors scripts/experiment_loto_selector.py exactly (same folds, same
fit_steps, same cluster bootstrap). Absolute Top-3 is not comparable across
folds; only the paired delta vs `bc` matters.

Usage:
    python scripts/experiment_three_ablations.py --smoke --folds 20260004
    python scripts/experiment_three_ablations.py --seeds 42 43 \
        --out reports/three_ablations.json
"""
from __future__ import annotations
import os
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))

import experiment_loto_selector as loto
import evaluate_selector_v25 as v25
import evaluate_selector_v27 as v27
from evaluate_selector_v28 import append_composition
from evaluate_91m_meta_prior import load_daily  # noqa: F401  (keep import parity)
from evaluate_oct_holdout import build_table, load_data
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET
from selector_kb_value import KBValue, attach_kb_to_rows

ROOT = Path(__file__).resolve().parents[1]
PHASES = {"ban": {0, 2}, "pick": {1, 3}}
CONFIGS = {
    "bc":        {"kb": False, "search": False, "lam": 0.0},
    "bc_kb":     {"kb": True,  "search": False, "lam": 0.0},
    "bc_kb_srch":{"kb": True,  "search": True,  "lam": 1.0},
}
BASE_CFG = ("v29np", "wide", True, False, None, False)  # name,pool,comp,player,caps,style


def build_cfg_rows(rows, cfg_name, phase, ds, table):
    """Replicate loto.build_rows for the v29np backbone + optional KB column."""
    name, pool, comp, player, caps_mode, style = BASE_CFG
    rows = [r for r in rows if r["ph"] in PHASES[phase]]
    if comp:
        rows = append_composition(rows, ds, table)
    if not player:
        rows = v27.drop_player(rows, 6 if comp else 0)
    if CONFIGS[cfg_name]["kb"]:
        out = []
        for r in rows:
            rr = dict(r)
            extra = torch.tensor([[float(v)] for v in r["kb"]], dtype=torch.float32)
            rr["x"] = torch.cat([r["x"], extra], dim=1)
            out.append(rr)
        rows = out
    return rows


def search_adjust(scores, rows, table, kb, lam):
    """1-ply minimax: penalise candidate c by the best counter a legal opponent
    reply can play, using official designer counter edges. Reply set approximated
    by the same decision's candidate pool (documented approximation)."""
    hid_of = {int(i): int(h) for i, h in enumerate(table.hero_ids)}
    out = []
    for sc, r in zip(scores, rows):
        cands = [int(c) for c in r["cand"]]
        hids = [hid_of[c] for c in cands]
        adj = np.asarray(sc, dtype=np.float64).copy()
        for j, h in enumerate(hids):
            pressure = 0.0
            cb = kb.countered_by.get(h, {})
            for k, hk in enumerate(hids):
                if k == j:
                    continue
                pressure = max(pressure, cb.get(hk, 0.0))
            adj[j] -= lam * pressure
        out.append(adj)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="1 seed, 120 steps, no full run")
    ap.add_argument("--folds", nargs="+", default=[lid for lid, _ in loto.TOURNAMENTS])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--mode", choices=["loto", "forward"], default="loto")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/three_ablations.json")
    ap.add_argument("--meta", type=Path, default=ROOT / "runs/agent_kpl_v12_patch/hero_meta.npz")
    ap.add_argument("--patch-descriptors", type=Path,
                    default=ROOT / "runs/agent_kpl_v12_patch/patch_descriptors.npz")
    ap.add_argument("--raw-games", type=Path,
                    default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    args = ap.parse_args()
    torch.set_num_threads(4)

    # ---- load cache (identical to loto reload path) ----
    cache = torch.load(loto.CACHE, map_location="cpu", weights_only=False)
    blob = torch.load(loto.ROWS, map_location="cpu", weights_only=False)
    rows_all, league_of = blob["rows"], blob["league_of"]
    print(f"[cache] loaded; pools={list(rows_all)}", flush=True)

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
    pool_games = games_all[(games_all["date"] >= loto.LOTO_START) &
                           (games_all["date"] < loto.LOTO_END)].copy()
    data, _ = load_data(pool_games, table, 20, lineups_map, player_vocab,
                        player_pool, form_map, patch_descriptors=patch_desc)
    if len(data["actions"]) != len(league_of):
        raise SystemExit("row cache / data length mismatch -- rebuild LOTO cache")

    # ---- attach KB designer value to every row (global di still valid) ----
    kb = KBValue()
    attach_kb_to_rows(rows_all, data, table, kb)
    print("[kb] attached designer value to candidate rows", flush=True)

    seeds = [42] if args.smoke else args.seeds
    steps = 120 if args.smoke else args.steps
    args.lr, args.wd, args.label_smooth, args.patience = 1e-3, 1e-3, 0.0, 60

    report = {
        "protocol": f"three-ablations / {args.mode} (LOTO, tournament cluster bootstrap)",
        "configs": list(CONFIGS), "seeds": seeds, "steps": steps,
        "kb_formula": "0.35*SYN + 0.35*CTR + 0.30*GAP (designer knowledge, no win rates)",
        "search": "1-ply minimax: score -= lam * best opponent counter in candidate pool; lam=1.0",
        "n_decisions": int(len(data["actions"])), "n_series": int(pd.Series(data["series_ids"]).nunique()),
        "folds": {},
    }
    t_start = time.time()
    sidecar_hits, sidecar_series = {}, {}
    for j, (test_lid, test_name) in enumerate(loto.TOURNAMENTS):
        if test_lid not in args.folds:
            continue
        if args.mode == "loto":
            val_lid = (loto.TOURNAMENTS[j-1] if j > 0 else loto.TOURNAMENTS[j+1])[0]
            train_lids = [l for l, _ in loto.TOURNAMENTS if l not in (test_lid, val_lid)]
        else:
            if j == 0:
                continue
            val_lid = loto.TOURNAMENTS[j-1][0]
            train_lids = [l for l, _ in loto.TOURNAMENTS[:j-1]]
            if not train_lids:
                continue
        print(f"\n=== fold test={test_lid}({test_name}) val={val_lid} ===", flush=True)
        fold = {"val": val_lid, "train": train_lids, "phases": {}}
        for phase in ("ban", "pick"):
            entry = {}
            for cname, ccfg in CONFIGS.items():
                splits = loto.make_splits(data, rows_all[BASE_CFG[1]], league_of,
                                          test_lid, val_lid, train_lids=train_lids)
                rows_by = {s: build_cfg_rows(splits[s][0], cname, phase, splits[s][1], table)
                           for s in ("train", "val", "test")}
                tr, va, te = rows_by["train"], rows_by["val"], rows_by["test"]
                arch = "attn" if phase == "ban" else "mlp"
                d_in = tr[0]["x"].shape[1]
                seed_scores = []
                for sd in seeds:
                    torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase])
                    np.random.seed(sd)
                    model = v27.SetAttentionRanker(d_in) if arch == "attn" else v27.MaskedMLP(d_in)
                    model = loto.fit_steps(model, tr, va, args, steps=steps)
                    sc = v27.score_rows("torch", model, te)
                    if ccfg["search"]:
                        sc = search_adjust(sc, te, table, kb, ccfg["lam"])
                    seed_scores.append([np.asarray(a, dtype=np.float64) for a in sc])
                ens = [np.mean([s[i] for s in seed_scores], axis=0) for i in range(len(te))]
                e1, e3 = v27.rank_metrics(te, ens)
                entry[cname] = {"input_dim": d_in, "n_test": len(te),
                                "top1": float(e1.mean()), "top3": float(e3.mean()),
                                "_hits3": e3}
                sidecar_hits[f"{test_lid}_{phase}_{cname}"] = np.asarray(e3, dtype=float)
                print(f"  [{phase}/{cname}] top3 {e3.mean():.4f} dim={d_in}", flush=True)
            # series ids for these test decisions (local di into the test ds)
            td = splits["test"][1]
            sidecar_series[f"{test_lid}_{phase}"] = np.asarray(
                [td["series_ids"][int(r["di"])] for r in te], dtype=object)
            fold["phases"][phase] = entry
        # flush raw hits + series ids; jsonable() strips _hits3 from the JSON
        sc = str(args.out) + ".hits.npz"
        np.savez(sc, **sidecar_hits, **sidecar_series)
        print(f"  [sidecar] saved {len(sidecar_hits)} hit vectors to {sc}", flush=True)
        report["folds"][test_lid] = fold
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(loto.jsonable(report), ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(f"  fold done, elapsed {time.time()-t_start:.0f}s", flush=True)

    # ---- paired summary vs bc, tournament cluster bootstrap ----
    summary = {}
    for phase in ("ban", "pick"):
        s = {}
        for cname in CONFIGS:
            if cname == "bc":
                s[cname] = {"top3": float(np.mean([report["folds"][l]["phases"][phase][cname]["top3"]
                                                   for l in report["folds"]]))}
                continue
            deltas = []
            for l in report["folds"]:
                a = report["folds"][l]["phases"][phase]["bc"]["_hits3"]
                b = report["folds"][l]["phases"][phase][cname]["_hits3"]
                deltas.append(float(np.asarray(b).mean() - np.asarray(a).mean()))
            stat = loto.cluster_boot_delta(np.asarray(deltas), seed=0)
            need = int(np.ceil(0.75 * stat["folds"]))
            stat["sign_threshold"] = need
            stat["passes_rule"] = bool(stat["sign_positive"] >= need and stat["ci95"][0] > 0)
            stat["deltas_by_fold"] = {l: round(d, 5) for l, d in zip(report["folds"], deltas)}
            s[cname] = stat
        summary[phase] = s
    report["summary"] = summary
    args.out.write_text(json.dumps(loto.jsonable(report), ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print("\n==== SUMMARY (paired vs bc, tournament cluster bootstrap) ====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
