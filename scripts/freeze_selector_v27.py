"""Freeze the v27 per-phase winners into deployment checkpoints.

v27 result: the ban and pick phases want different rankers.  Ban benefits from
candidate self-attention on a wide pool (set interaction: "if we ban A, B becomes
their pick"), pick does not (it is dominated by role completion and individual
comfort, where the pointwise MLP is already the better inductive bias).

This script retrains the chosen (arch, pool) pair per phase on train/val, keeps a
seed ensemble, and writes the same checkpoint contract the serve runtime already
consumes -- ``state_dicts``/``input_dim``/``norms`` -- plus the new keys
``arch`` and ``pool_topk`` so ``selector_runtime`` can rebuild the candidate set
and instantiate the right module.

Usage
-----
    python scripts/freeze_selector_v27.py --ban-arch attn --ban-pool wide \
                                          --pick-arch mlp --pick-pool base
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_selector_v27 as v27  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ban-arch", default="attn", choices=["mlp", "attn"])
    ap.add_argument("--ban-pool", default="wide", choices=["base", "wide", "full"])
    ap.add_argument("--pick-arch", default="mlp", choices=["mlp", "attn"])
    ap.add_argument("--pick-pool", default="base", choices=["base", "wide", "full"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46, 47, 48, 49])
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"))
    ap.add_argument("--out-prefix", type=Path, default=Path("runs/selector_v27_ens"))
    ap.add_argument("--report", type=Path, default=Path("reports/selector_v27_ensemble.json"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--patch-descriptors", type=Path,
                    default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    ap.add_argument("--raw-games", type=Path,
                    default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--train-start", default="2026-08-01")
    ap.add_argument("--train-end", default="2026-09-01")
    ap.add_argument("--val-start", default="2026-09-01")
    ap.add_argument("--val-end", default="2026-10-01")
    ap.add_argument("--test-start", default="2026-10-01")
    ap.add_argument("--test-end", default="2026-11-01")
    args = ap.parse_args()

    torch.set_num_threads(4)
    data, table = v27.load_splits(args)
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"]

    # serve-time normalisation constants (same convention as freeze_selector_v25)
    def norm(t):
        x = t.numpy().astype(np.float64)
        return {"mean": float(x.mean()), "std": float(x.std() + 1e-6)}

    norms = {
        "rel": norm(torch.cat(list(cache["rel"].values()))),
        "banrel": norm(torch.cat(list(cache["banrel"].values()))),
    }

    report = {"norms": norms, "phases": {}}
    for phase, ps in PHASES.items():
        pool = args.ban_pool if phase == "ban" else args.pick_pool
        arch = args.ban_arch if phase == "ban" else args.pick_arch
        rows = {
            k: [r for r in rows_all[pool][k] if r["ph"] in ps]
            for k in ("train", "val", "test")
        }
        d_in = rows["train"][0]["x"].shape[1]
        state_dicts, per_seed, scores = [], [], []
        for sd in args.seeds:
            torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase])
            np.random.seed(sd)
            model = v27.MaskedMLP(d_in) if arch == "mlp" else v27.SetAttentionRanker(d_in)
            model = v27.fit_torch(model, rows["train"], rows["val"], args)
            _, v3 = v27.rank_metrics(rows["val"], v27.score_rows("torch", model, rows["val"]))
            h1, h3 = v27.rank_metrics(rows["test"], v27.score_rows("torch", model, rows["test"]))
            state_dicts.append(copy.deepcopy(model.state_dict()))
            per_seed.append({"seed": sd, "val_top3": float(v3.mean()),
                             "test_top1": float(h1.mean()), "test_top3": float(h3.mean())})
            print(f"[{phase}] seed {sd}: val {v3.mean():.4f} test3 {h3.mean():.4f}", flush=True)

        # ensemble score on test
        x, _y, pad = v27.pack(rows["test"])
        with torch.no_grad():
            all_scores = []
            for sd_dict in state_dicts:
                m = v27.MaskedMLP(d_in) if arch == "mlp" else v27.SetAttentionRanker(d_in)
                m.load_state_dict(sd_dict)
                m.eval()
                s = m(x, pad).numpy()
                all_scores.append(v27.split_packed(s, rows["test"]))
        ens = [np.mean([s[i] for s in all_scores], axis=0) for i in range(len(rows["test"]))]
        e1, e3 = v27.rank_metrics(rows["test"], ens)

        out = Path(f"{args.out_prefix}_{phase}.pt")
        torch.save({
            "state_dicts": state_dicts,
            "input_dim": d_in,
            "arch": arch,
            "pool": pool,
            "pool_topk": v27.POOL_K[pool],
            "use_freq": False,
            "phase": phase,
            "seeds": per_seed,
            "norms": norms,
            "ensemble_top1": float(e1.mean()),
            "ensemble_top3": float(e3.mean()),
            "v9_dirs": ["runs/bc_seq_v9a42", "runs/bc_seq_v9a43"],
            "v12_dirs": ["runs/bc_seq_v12a42", "runs/bc_seq_v12a43"],
            "v12_ppo": "runs/agent_kpl_v12_patch/policy_ppo.pt",
        }, out)
        report["phases"][phase] = {
            "arch": arch, "pool": pool, "input_dim": d_in,
            "n_test": len(rows["test"]),
            "per_seed": per_seed,
            "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()),
        }
        print(f"[save] {out}  ens test1 {e1.mean():.4f} test3 {e3.mean():.4f}", flush=True)

    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    b = report["phases"]["ban"]["ens_top3"]
    p = report["phases"]["pick"]["ens_top3"]
    print(f"\n== frozen ==\nban {b:.4f} pick {p:.4f} overall {(b + p) / 2:.4f} "
          f"[deployed v25: 0.4785]")


if __name__ == "__main__":
    main()
