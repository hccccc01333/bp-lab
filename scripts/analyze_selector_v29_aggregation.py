"""v29 aggregation study: how should the 8 seed scores be combined?

The deployment ensemble currently averages raw scores across seeds.  With 8
seeds there are several defensible alternatives, and temperature is the only
knob that can actually change a Top-k ranking (a single model's Top-k is
invariant to monotone rescaling, so "temperature scaling" is only meaningful
for a *mixture*):

- ``score_mean``   mean of raw scores (current behaviour)
- ``prob_mean``    mean of softmax(s / T) -- a log-sum-exp style mixture
- ``median``       coordinate-wise median (robust to one bad seed)
- ``vote``         rank by how many seeds put the hero in their own top-1 / top-3
- ``val_weighted`` seeds weighted by their September validation Top-3

Everything is evaluated on the frozen v29 checkpoints, so this is a pure
inference-time study: no retraining, no new data.

Usage
-----
    python scripts/analyze_selector_v29_aggregation.py
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_selector_v27 as v27  # noqa: E402
from evaluate_selector_v28 import append_composition  # noqa: E402

GROUPS = {"ban": (0, 2), "pick": (1, 3)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ban-ckpt", type=Path, default=Path("runs/selector_v29_ens_ban.pt"))
    ap.add_argument("--pick-ckpt", type=Path, default=Path("runs/selector_v29_ens_pick.pt"))
    ap.add_argument("--pool", default="wide", choices=["base", "wide", "full"])
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"))
    ap.add_argument("--temps", type=float, nargs="+", default=[0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--out", type=Path, default=Path("reports/selector_v29_aggregation.json"))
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
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"][args.pool]
    rows = {k: append_composition(v, data[k], table) for k, v in rows_all.items()}

    report = {"pool": args.pool, "phases": {}}
    for group, phases in GROUPS.items():
        ckpt = args.ban_ckpt if group == "ban" else args.pick_ckpt
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        d = int(blob["input_dim"])
        arch = blob.get("arch", "mlp")
        te = [r for r in rows["test"] if r["ph"] in phases]
        seed_scores, val_scores = [], []
        for sd in blob["state_dicts"]:
            m = v27.MaskedMLP(d) if arch == "mlp" else v27.SetAttentionRanker(d)
            m.load_state_dict(sd)
            m.eval()
            for target, store in ((te, seed_scores),):
                x, _y, pad = v27.pack(target)
                with torch.no_grad():
                    store.append(v27.split_packed(m(x, pad).numpy(), target))
        val_top = [s["val_top3"] for s in blob.get("seeds", [])]
        if len(val_top) != len(seed_scores):
            val_top = [1.0] * len(seed_scores)

        def evaluate(scores, name):
            h1, h3 = v27.rank_metrics(te, scores)
            return {"top1": float(h1.mean()), "top3": float(h3.mean())}

        out = {}
        # score mean
        out["score_mean"] = evaluate(
            [np.mean([s[i] for s in seed_scores], axis=0) for i in range(len(te))], "score_mean")

        # probability mean at several temperatures
        for temp in args.temps:
            ens = []
            for i in range(len(te)):
                probs = []
                for s in seed_scores:
                    v = s[i] / temp
                    p = np.exp(v - v.max())
                    probs.append(p / p.sum())
                ens.append(np.mean(probs, axis=0))
            out[f"prob_mean_T{temp:g}"] = evaluate(ens, "prob")

        # median
        out["median"] = evaluate(
            [np.median(np.stack([s[i] for s in seed_scores]), axis=0) for i in range(len(te))],
            "median")

        # vote: count seeds whose own top-k contains the candidate, tie-break by score
        for k in (1, 3):
            ens = []
            for i in range(len(te)):
                votes = np.zeros(len(te[i]["x"]))
                tot = np.zeros(len(te[i]["x"]))
                for s in seed_scores:
                    order = np.argsort(-s[i])[:k]
                    votes[order] += 1.0
                    z = s[i] - s[i].mean()
                    tot += z / (z.std() + 1e-9)
                ens.append(votes * 1000.0 + tot)
            out[f"vote_top{k}"] = evaluate(ens, f"vote{k}")

        # validation-weighted score mean
        w = np.exp(np.asarray(val_top, dtype=np.float64) / 0.02)
        w = w / w.sum()
        out["val_weighted"] = evaluate(
            [np.sum([w[j] * seed_scores[j][i] for j in range(len(seed_scores))], axis=0)
             for i in range(len(te))], "val_weighted")

        best = max(out, key=lambda n: out[n]["top3"])
        report["phases"][group] = {"n": len(te), "variants": out, "best": best,
                                   "delta_best_vs_prod": out[best]["top3"] - out["score_mean"]["top3"]}
        print(f"\n[{group}] n {len(te)}  (prod = score_mean)")
        for name, r in sorted(out.items(), key=lambda kv: -kv[1]["top3"]):
            print(f"  {name:16s} top1 {r['top1']:.4f} top3 {r['top3']:.4f}")

    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {args.out}")


if __name__ == "__main__":
    main()
