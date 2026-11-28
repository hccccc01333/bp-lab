"""Controlled test of the data-scarcity mechanism behind LOTO capability gains.

Motivation
----------
In forward-chain, capability-feature gains on pick fall monotonically as more
tournaments enter training (rho = -0.94, p = .005).  But forward confounds two
variables: more data AND a newer meta.  This experiment holds the test
tournament (hence the meta) FIXED and varies only the amount of training data
by randomly subsampling the same earlier-tournament rows to 15% / 40% / 100%.

If the paired delta (v31raw - v29np) shrinks as training rows grow, capability
features act as a knowledge prior that substitutes for data.  If it stays flat,
the forward trend is meta drift instead.

Each (test, fraction, config, seed) trains a fresh model.  The subsample is
identical for both configs at a given (test, fraction), so the comparison is
paired on exactly the same test decisions.

Usage:
    python scripts/experiment_scarcity.py --tests 20250004 20260001 20260003 \
        --fractions 0.15 0.4 1.0 --configs v29np v31raw --seeds 42 43
"""

from __future__ import annotations
import os

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_selector_v27 as v27  # noqa: E402
from experiment_loto_selector import (  # noqa: E402
    CONFIGS, CACHE, ROWS, TOURNAMENTS, build_rows, cluster_boot_delta,
    fit_steps, make_splits, subset_data,
)
from evaluate_camp_relation_prior import load_relation_matrices  # noqa: E402
from evaluate_91m_meta_prior import feature_prior, load_daily, rolling_zscores  # noqa: E402
from evaluate_oct_holdout import build_table, load_data  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402
import evaluate_selector_v25 as v25  # noqa: E402

from experiment_loto_selector import LOTO_START, LOTO_END  # noqa: E402

OUT = Path("reports/selector_scarcity.json")
REPORT = Path("reports/selector_scarcity.md")


def load_everything(args):
    """Rebuild data/table exactly as experiment_loto_selector.build_cache does."""
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    blob = torch.load(ROWS, map_location="cpu", weights_only=False)
    rows_all, league_of = blob["rows"], blob["league_of"]

    games_all = pd.read_parquet(GAMES_PARQUET)
    games_all = games_all[(games_all["ban_count"] == 5) &
                          (games_all["date"] >= "2024-10-01")].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = build_table(games_all, "2026-10-01", 42, heroes, hero_ids, args.meta)
    lineups_map, player_vocab, player_pool, form_map = v25.seq.build_player_context(
        args.raw_games, table, "2026-07-01")
    patch_desc = v25.seq.load_patch_descriptors(args.patch_descriptors)
    pool_games = games_all[(games_all["date"] >= LOTO_START) &
                           (games_all["date"] < LOTO_END)].copy()
    data, _ = load_data(pool_games, table, 20, lineups_map, player_vocab,
                        player_pool, form_map, patch_descriptors=patch_desc)
    if len(data["actions"]) != len(league_of):
        raise SystemExit("row cache / data length mismatch -- rebuild the LOTO cache")
    caps, _ = None, None
    from evaluate_selector_v31_capabilities import load_caps
    caps, _ = load_caps(args.caps)
    import evaluate_selector_v35_teamstyle as v35
    hist, rate = v35.build_history(games_all)
    return data, table, rows_all, league_of, caps, hist, rate


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tests", nargs="+", default=["20250004", "20260001", "20260003"])
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.15, 0.4, 1.0])
    ap.add_argument("--configs", nargs="+", default=["v29np", "v31raw"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--report", type=Path, default=REPORT)
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--patch-descriptors", type=Path,
                    default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--raw-games", type=Path,
                    default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    args = ap.parse_args()

    torch.set_num_threads(4)
    data, table, rows_all, league_of, caps, hist, rate = load_everything(args)
    by_name = {c[0]: c for c in CONFIGS}
    configs = [by_name[n] for n in args.configs]
    if "v29np" not in args.configs:
        raise SystemExit("v29np reference is required")

    report = {"protocol": "fixed-meta training-size sweep (paired against v29np)",
              "tests": args.tests, "fractions": args.fractions,
              "configs": args.configs, "seeds": args.seeds, "cells": {}}
    t0 = time.time()

    for j, test_lid in enumerate(args.tests):
        idx = [k for k, (lid, _) in enumerate(TOURNAMENTS) if lid == test_lid]
        if not idx:
            raise SystemExit(f"unknown test tournament {test_lid}")
        j = idx[0]
        val_lid = TOURNAMENTS[j - 1][0]
        train_lids = [lid for lid, _ in TOURNAMENTS[:j - 1]]
        print(f"\n=== test={test_lid} val={val_lid} train={','.join(train_lids)} ===", flush=True)

        for frac in args.fractions:
            splits_full = make_splits(data, rows_all["wide"], league_of,
                                      test_lid, val_lid, train_lids=train_lids)
            tr_rows, tr_data = splits_full["train"]
            if frac < 1.0:
                mask = np.isin(league_of, train_lids)
                gidx = np.flatnonzero(mask)
                rng = np.random.default_rng(20261119 + j)
                keep = np.sort(rng.choice(len(gidx),
                                          size=int(round(frac * len(gidx))),
                                          replace=False))
                local = {int(g): i for i, g in enumerate(keep)}
                tr_rows = []
                for g in keep:
                    rr = dict(splits_full["train"][0][int(g)])
                    rr["di"] = local[int(g)]
                    tr_rows.append(rr)
                tr_data = subset_data(data, gidx[keep])

            cell = {"n_train": len(tr_rows), "phases": {}}
            for phase in ("ban", "pick"):
                entry = {}
                for cfg in configs:
                    name = cfg[0]
                    tr = build_rows(tr_rows, tr_data, table, caps, hist, rate, cfg, phase)
                    va = build_rows(splits_full["val"][0], splits_full["val"][1],
                                    table, caps, hist, rate, cfg, phase)
                    te = build_rows(splits_full["test"][0], splits_full["test"][1],
                                    table, caps, hist, rate, cfg, phase)
                    arch = "attn" if phase == "ban" else "mlp"
                    seed_scores = []
                    for sd in args.seeds:
                        torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase])
                        np.random.seed(sd)
                        model = v27.SetAttentionRanker(tr[0]["x"].shape[1]) if arch == "attn" \
                            else v27.MaskedMLP(tr[0]["x"].shape[1])
                        model = fit_steps(model, tr, va, args, steps=args.steps)
                        seed_scores.append([np.asarray(a, dtype=np.float64)
                                            for a in v27.score_rows("torch", model, te)])
                    ens = [np.mean([s[i] for s in seed_scores], axis=0)
                           for i in range(len(te))]
                    _, e3 = v27.rank_metrics(te, ens)
                    entry[name] = {"top3": float(e3.mean()), "_hits3": e3}
                    print(f"  {phase}/{name} frac={frac:.2f} top3={e3.mean():.4f}", flush=True)
                ref = entry["v29np"]["_hits3"]
                for name in args.configs:
                    if name == "v29np":
                        continue
                    entry[name]["delta"] = float(np.asarray(entry[name]["_hits3"]).mean()
                                                 - np.asarray(ref).mean())
                cell["phases"][phase] = entry
            key = f"{test_lid}@{frac:.2f}"
            report["cells"][key] = cell
            print(f"  cell done, elapsed {time.time()-t0:.0f}s", flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                           default=lambda o: o.tolist()), encoding="utf-8")

    # -------- summary: does the gap shrink as training data grows? --------
    summary = {}
    for phase in ("ban", "pick"):
        rows = []
        for frac in args.fractions:
            keys = [f"{t}@{frac:.2f}" for t in args.tests]
            for name in args.configs:
                if name == "v29np":
                    continue
                ds = np.asarray([report["cells"][k]["phases"][phase][name]["delta"]
                                 for k in keys])
                st = cluster_boot_delta(ds)
                rows.append({"frac": frac, "config": name, "delta": st["delta"],
                             "ci95": st["ci95"], "sign": st["sign_positive"],
                             "per_test": {t: float(d) for t, d in zip(args.tests, ds)},
                             "n_train": [report["cells"][k]["n_train"] for k in keys]})
        summary[phase] = rows
    report["summary"] = summary
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                   default=lambda o: o.tolist()), encoding="utf-8")

    lines = ["# 训练量扫描：能力特征是否作为小数据先验", "",
             f"> 固定测试赛事（{', '.join(args.tests)}），只随机子采样训练行；"
             f"配对差值 = 配置 − v29np。", "",
             "| phase | config | train frac | n_train | Δpp | 95% CI | sign |",
             "|---|---|---:|---:|---:|---|---:|"]
    for phase, rows in summary.items():
        for r in rows:
            lines.append(f"| {phase} | {r['config']} | {r['frac']:.2f} | "
                         f"{int(np.mean(r['n_train']))} | {r['delta']*100:+.2f} | "
                         f"[{r['ci95'][0]*100:+.2f}, {r['ci95'][1]*100:+.2f}] | "
                         f"{r['sign']}/{len(args.tests)} |")
    lines += ["", "## 逐测试赛事差值", "", "| phase | config | frac | " +
              " | ".join(args.tests) + " |", "|---|---|---:|" + "---:|" * len(args.tests)]
    for phase, rows in summary.items():
        for r in rows:
            lines.append(f"| {phase} | {r['config']} | {r['frac']:.2f} | " +
                         " | ".join(f"{r['per_test'][t]*100:+.2f}" for t in args.tests) + " |")
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[out] {args.out} / {args.report} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
