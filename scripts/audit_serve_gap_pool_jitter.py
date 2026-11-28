"""Serve-vs-offline gap: is it candidate-pool jitter or feature construction?

The serve path and the offline batch disagree on the base-model argmax for ~6% of
decisions (report verify_selector_runtime: argmax_match ~0.93 after the time
feature fix).  That jitter changes the candidate pool, which changes the Top-3
independent of any selector bug.

This script measures the sensitivity of the frozen pick head to pool jitter:
with probability p, drop one random candidate (mimicking a pool member that the
serve path would not have proposed) and recompute Top-3.  If a few percent of
pool changes explains most of the observed 0.49pp serve gap, the remaining work
is base-model inference parity, not selector features.
"""

from __future__ import annotations
import os

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_selector_v27 as v27  # noqa: E402
from evaluate_selector_v28 import append_composition  # noqa: E402
from evaluate_selector_v33_exchange import score_frozen  # noqa: E402


def top3_hits(rows, scores):
    h1, h3 = [], []
    for r, s in zip(rows, scores):
        order = np.argsort(-s)
        h1.append(int(r["cand"][int(order[0])] == r["expert"]))
        h3.append(int(r["expert"] in [r["cand"][int(j)] for j in order[:3]]))
    return np.asarray(h1), np.asarray(h3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", default="wide", choices=["base", "wide", "full"])
    ap.add_argument("--ref-pick", type=Path, default=Path("runs/selector_v29np_ens_pick.pt"))
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--drop-prob", type=float, nargs="+", default=[0.02, 0.06, 0.10, 0.20])
    ap.add_argument("--out", type=Path, default=Path("reports/serve_gap_pool_jitter.json"))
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
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"]
    rows = [r for r in rows_all[args.pool]["test"] if r["ph"] in (1, 3)]
    rows = append_composition(rows, data["test"], table)
    rows = v27.drop_player(rows, 6)
    scores = score_frozen(args.ref_pick, rows)
    base1, base3 = top3_hits(rows, scores)

    result = {"n": len(rows), "baseline_top1": float(base1.mean()),
              "baseline_top3": float(base3.mean()), "jitter": {}}
    print(f"baseline pick top1 {base1.mean():.4f} top3 {base3.mean():.4f}  (n={len(rows)})")

    rng = np.random.default_rng(0)
    for p in args.drop_prob:
        t3s, t1s = [], []
        for _ in range(args.trials):
            j_rows, j_scores = [], []
            for r, s in zip(rows, scores):
                if len(r["cand"]) > 3 and rng.random() < p:
                    j = int(rng.integers(0, len(r["cand"])))
                    keep = [i for i in range(len(r["cand"])) if i != j]
                else:
                    keep = list(range(len(r["cand"])))
                nr = dict(r)
                nr["cand"] = [r["cand"][i] for i in keep]
                nr["label"] = keep.index(r["label"]) if r["label"] in keep else -1
                j_rows.append(nr)
                j_scores.append(np.asarray([s[i] for i in keep]))
            h1, h3 = top3_hits(j_rows, j_scores)
            t1s.append(h1.mean())
            t3s.append(h3.mean())
        delta = float(np.mean(t3s) - base3.mean())
        result["jitter"][str(p)] = {
            "top1_mean": float(np.mean(t1s)), "top3_mean": float(np.mean(t3s)),
            "top3_delta": delta, "top3_std": float(np.std(t3s)),
        }
        print(f"drop p={p:.2f}: top3 {np.mean(t3s):.4f} ({delta*100:+.2f}pp) "
              f"std {np.std(t3s)*100:.2f}pp")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    import json
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {args.out}")


if __name__ == "__main__":
    main()
