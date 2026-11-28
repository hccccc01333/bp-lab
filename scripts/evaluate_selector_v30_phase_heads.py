"""v30: per-exact-phase heads (ban1 / pick1 / ban2 / pick2) vs the two v29 heads.

v24 split the selector into ban/pick heads.  The candidate diagnostics show the
two phases inside each group are very different -- ban1 coverage 77.4% vs ban2
53.1%, pick1 62.1% vs pick2 57.3% -- so a four-way split is the natural next
question.  The cost is data: 2,300 training decisions become ~575 per head.

This script also reports the per-exact-phase breakdown of the deployed v29
ensemble, which is where the analysis of "which decisions did we actually fix"
has to start.

Usage
-----
    python scripts/evaluate_selector_v30_phase_heads.py --seeds 42 43 44 45 46 47 48 49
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
from evaluate_selector_v28 import append_composition  # noqa: E402

EXACT = {0: "ban1", 1: "pick1", 2: "ban2", 3: "pick2"}
GROUP = {0: "ban", 1: "pick", 2: "ban", 3: "pick"}


def phase_hits(rows, scores, phase: int):
    idx = [i for i, r in enumerate(rows) if r["ph"] == phase]
    if not idx:
        return None
    sub = [rows[i] for i in idx]
    sc = [scores[i] for i in idx]
    h1, h3 = v27.rank_metrics(sub, sc)
    return {"n": len(sub), "top1": float(h1.mean()), "top3": float(h3.mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46, 47, 48, 49])
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--pool", default="wide", choices=["base", "wide", "full"])
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"))
    ap.add_argument("--v29-ban", type=Path, default=Path("runs/selector_v29_ens_ban.pt"))
    ap.add_argument("--v29-pick", type=Path, default=Path("runs/selector_v29_ens_pick.pt"))
    ap.add_argument("--out", type=Path, default=Path("reports/selector_v30_phase_heads.json"))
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
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"][args.pool]
    rows = {k: append_composition(v, data[k], table) for k, v in rows_all.items()}
    te = rows["test"]

    report = {"pool": args.pool, "seeds": args.seeds, "baseline_v29": {}, "fine_heads": {}}

    # ---- baseline: deployed v29 heads, per exact phase -------------------
    for grp, path in (("ban", args.v29_ban), ("pick", args.v29_pick)):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        d = int(blob["input_dim"])
        arch = blob.get("arch", "mlp")
        te_g = [r for r in te if GROUP[r["ph"]] == grp]
        score_list = []
        for sd in blob["state_dicts"]:
            m = v27.MaskedMLP(d) if arch == "mlp" else v27.SetAttentionRanker(d)
            m.load_state_dict(sd)
            m.eval()
            x, _y, pad = v27.pack(te_g)
            with torch.no_grad():
                score_list.append(v27.split_packed(m(x, pad).numpy(), te_g))
        ens = [np.mean([s[i] for s in score_list], axis=0) for i in range(len(te_g))]
        for ph in (0, 2) if grp == "ban" else (1, 3):
            report["baseline_v29"][EXACT[ph]] = phase_hits(te_g, ens, ph)
        h1, h3 = v27.rank_metrics(te_g, ens)
        report["baseline_v29"][f"{grp}_all"] = {"n": len(te_g), "top1": float(h1.mean()),
                                               "top3": float(h3.mean())}
        print(f"[baseline {grp}] n {len(te_g)} top1 {h1.mean():.4f} top3 {h3.mean():.4f}",
              flush=True)

    # ---- fine heads: one MLP per exact phase ----------------------------
    for ph, name in EXACT.items():
        tr = [r for r in rows["train"] if r["ph"] == ph]
        va = [r for r in rows["val"] if r["ph"] == ph]
        te_p = [r for r in te if r["ph"] == ph]
        if len(tr) < 100:
            print(f"[{name}] too few rows ({len(tr)}), skipped", flush=True)
            continue
        d_in = tr[0]["x"].shape[1]
        scores, per_seed = [], []
        for sd in args.seeds:
            torch.manual_seed(sd * 100 + ph)
            np.random.seed(sd)
            model = v27.fit_torch(v27.MaskedMLP(d_in), tr, va, args)
            _, v3 = v27.rank_metrics(va, v27.score_rows("torch", model, va))
            h1, h3 = v27.rank_metrics(te_p, v27.score_rows("torch", model, te_p))
            per_seed.append({"seed": sd, "val_top3": float(v3.mean()),
                             "test_top1": float(h1.mean()), "test_top3": float(h3.mean())})
            scores.append([np.asarray(a, dtype=np.float64)
                           for a in v27.score_rows("torch", model, te_p)])
            print(f"[{name}] seed {sd}: val {v3.mean():.4f} test3 {h3.mean():.4f}", flush=True)
        ens = [np.mean([s[i] for s in scores], axis=0) for i in range(len(te_p))]
        h1, h3 = v27.rank_metrics(te_p, ens)
        base = report["baseline_v29"].get(name) or {"top3": None}
        report["fine_heads"][name] = {
            "n": len(te_p), "n_train": len(tr), "per_seed": per_seed,
            "ens_top1": float(h1.mean()), "ens_top3": float(h3.mean()),
            "vs_two_head": (float(h3.mean()) - base["top3"]) if base["top3"] is not None else None,
        }

    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {args.out}")
    print("\n== per exact phase (Test Top-3) ==")
    for name in ("ban1", "pick1", "ban2", "pick2"):
        b = report["baseline_v29"].get(name)
        f = report["fine_heads"].get(name)
        bs = f"{b['top3']:.4f}" if b else "  n/a "
        fs = f"{f['ens_top3']:.4f} ({f['vs_two_head']*100:+.2f}pp)" if f else "  n/a "
        print(f"  {name:6s} two-head {bs} | fine {fs}")
    if all(n in report["fine_heads"] for n in ("ban1", "ban2")):
        ban_f = np.mean([report["fine_heads"]["ban1"]["ens_top3"],
                         report["fine_heads"]["ban2"]["ens_top3"]])
        pick_f = np.mean([report["fine_heads"]["pick1"]["ens_top3"],
                          report["fine_heads"]["pick2"]["ens_top3"]])
        ban_b = report["baseline_v29"]["ban_all"]["top3"]
        pick_b = report["baseline_v29"]["pick_all"]["top3"]
        print(f"\n  ban  two-head {ban_b:.4f} -> fine {ban_f:.4f}")
        print(f"  pick two-head {pick_b:.4f} -> fine {pick_f:.4f}")
        print(f"  overall two-head {(ban_b + pick_b) / 2:.4f} -> fine {(ban_f + pick_f) / 2:.4f}")


if __name__ == "__main__":
    main()
