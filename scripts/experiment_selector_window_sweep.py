"""预注册实验：selector 训练窗口长度扫描（协议 docs/selector_window_sweep_protocol.md）。

固定 base logits cache（fullhist），按行日期过滤训练窗口；test=2026-10 不变。
用法：.venv_llm\\Scripts\\python.exe scripts/experiment_selector_window_sweep.py --phases pick
产物：reports/selector_window_sweep_results.md / .json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
_site = os.environ.get("PY_SITE_PACKAGES")
if _site:
    sys.path.insert(0, _site)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402
from evaluate_selector_v28 import append_composition  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}
WINDOWS = {
    "M1": ("2026-07-01", "2026-08-01"),
    "M2": ("2026-06-01", "2026-08-01"),
    "M3": ("2026-05-01", "2026-08-01"),
    "M6": ("2026-02-01", "2026-08-01"),
    "FULL": ("2024-10-01", "2026-08-01"),
}
PRIMARY = "M2"
BASE = "M1"
CACHE = "runs/selector_v25_cache_fullhist.pt"
ROW_CACHE = Path("runs/_window_sweep_rows.pt")


def make_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path(CACHE))
    ap.add_argument("--v25-ban", type=Path, default=Path("runs/selector_v25_ens_ban.pt"))
    ap.add_argument("--v25-pick", type=Path, default=Path("runs/selector_v25_ens_pick.pt"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--patch-descriptors", type=Path, default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--train-start", default="2024-10-01")
    ap.add_argument("--train-end", default="2026-08-01")
    ap.add_argument("--val-start", default="2026-09-01")
    ap.add_argument("--val-end", default="2026-10-01")
    ap.add_argument("--test-start", default="2026-10-01")
    ap.add_argument("--test-end", default="2026-11-01")
    ap.add_argument("--pools", nargs="+", default=["wide"])
    ap.add_argument("--models", nargs="+", default=["mlp"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--lgb-estimators", type=int, default=400)
    ap.add_argument("--hn-rank", type=int, default=0)
    ap.add_argument("--sample-min-hits", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rows-cache", type=Path, default=ROW_CACHE)
    ap.add_argument("--out", type=Path, default=Path("reports/selector_window_sweep.json"))
    return ap.parse_args([])


def load_rows(args):
    if ROW_CACHE.exists():
        blob = torch.load(ROW_CACHE, map_location="cpu", weights_only=False)
        if blob.get("cache") == CACHE:
            print("[rows] loaded from", ROW_CACHE, flush=True)
            return blob["rows"], blob["days"]
    data, table = v27.load_splits(args)
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    camp_ban, camp_pick = v27.camp_vectors(args, table)
    rows_all = v27.build_rows_for_pool("wide", data, table, cache, camp_ban, camp_pick, args)
    rows_all = {k: append_composition(v, data[k], table) for k, v in rows_all.items()}
    rows_all = {k: v27.drop_player(v, 6) for k, v in rows_all.items()}  # v29np
    days = [str(x)[:10] for x in data["train"]["dates"]]
    torch.save({"cache": CACHE, "rows": rows_all, "days": days}, ROW_CACHE)
    print("[rows] wrote", ROW_CACHE, flush=True)
    return rows_all, days


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", nargs="+", default=["pick"], choices=["ban", "pick"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--raw-games", type=Path, default=None,
                    help="overrides raw prematch jsonl; v29np drops player dims, so an empty file is equivalent")
    cli = ap.parse_args()

    args = make_args()
    args.seeds = cli.seeds
    if cli.raw_games:
        args.raw_games = cli.raw_games
    torch.set_num_threads(4)
    rows, days = load_rows(args)
    print(f"[data] train_days={len(days)} test_rows={len(rows['test'])}", flush=True)

    out = {"protocol": "docs/selector_window_sweep_protocol.md",
           "cache": CACHE, "windows": WINDOWS, "seeds": cli.seeds, "phases": {}}

    for phase in cli.phases:
        ps = PHASES[phase]
        all_train = [r for r in rows["train"] if r["ph"] in ps]
        dated = [(r, days[r["di"]]) for r in all_train]
        va = [r for r in rows["val"] if r["ph"] in ps]
        te = [r for r in rows["test"] if r["ph"] in ps]
        arch = "attn" if phase == "ban" else "mlp"
        p = {"arch": arch, "n_test": len(te), "arms": {}}
        for name, (lo, hi) in WINDOWS.items():
            tr = [r for r, day in dated if lo <= day < hi]
            if cli.max_train and len(tr) > cli.max_train:
                idx = np.linspace(0, len(tr) - 1, cli.max_train).astype(int)
                tr = [tr[i] for i in idx]
            seed_hits = []
            for sd in cli.seeds:
                torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase])
                np.random.seed(sd)
                m = v27.SetAttentionRanker(tr[0]["x"].shape[1]) if arch == "attn" else v27.MaskedMLP(tr[0]["x"].shape[1])
                m = v27.fit_torch(m, tr, va, args)
                h1, h3 = v27.rank_metrics(te, v27.score_rows("torch", m, te))
                seed_hits.append((h1, h3))
                print(f"  [{phase}/{name}] seed {sd} top1={h1.mean():.4f} top3={h3.mean():.4f}", flush=True)
            ens1 = np.mean([s[0] for s in seed_hits], axis=0)
            ens3 = np.mean([s[1] for s in seed_hits], axis=0)
            p["arms"][name] = {
                "n_train": len(tr),
                "top1": round(float(ens1.mean()), 4),
                "top3": round(float(ens3.mean()), 4),
                "_hits3": ens3,
            }
            print(f"  [{phase}/{name}] ENS top3={ens3.mean():.4f} n={len(tr)}", flush=True)

        base_hits = p["arms"][BASE]["_hits3"]
        full_hits = p["arms"]["FULL"]["_hits3"]
        for name in WINDOWS:
            p["arms"][name]["paired_vs_M1"] = v27.paired_delta(base_hits, p["arms"][name]["_hits3"])
            p["arms"][name]["paired_vs_FULL"] = v27.paired_delta(full_hits, p["arms"][name]["_hits3"])
        for arm in p["arms"].values():
            arm.pop("_hits3", None)
        out["phases"][phase] = p

    path = ROOT / f"reports/selector_window_sweep_{'_'.join(cli.phases)}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
