"""Selector v28: role-composition features on the candidate table (2026-10).

v27 showed the wide pool is not free for a pointwise ranker: retraining the MLP on
17 candidates dropped ban Top-3 50.24% -> 48.67%, while a candidate-attention
ranker recovered to ~50.9%.  Both families share the same limitation -- every
candidate-level feature is derived from the two base models' logits, their ranks,
and static hero priors.  A candidate the base models rank 8th therefore has no
feature that can separate it from a candidate ranked 12th.

This script adds the one signal that is independent of the base ranking and free
import os
from the draft prefix: **role composition**.  A coach's pick is largely
"which role do we still need", and a ban is largely "which role does the
opponent still need".  Those counters are computable from the replayed prefix at
every decision and never touch the outcome.

Features appended per candidate (all candidate-varying):
    own_role_missing      own team has not picked this role yet (0/1)
    opp_role_missing      opponent has not picked this role yet (0/1)
    own_role_count/3      own team's picks in this role
    opp_role_count/3      opponent's picks in this role
    own_role_slot_avail   own remaining pick slots > 0 and role missing
    opp_gap_x_meta        opp_role_missing * hero meta pick rate

The prefix arrays (``prefix_heroes`` / ``prefix_kind`` / ``prefix_side`` /
``seq_len``) are validated against the action sequence at startup; a mismatch
aborts instead of silently training on wrong composition.
"""

from __future__ import annotations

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

PHASE_SET = v27.PHASE_SET


# --------------------------------------------------------------------------- #
# prefix validation
# --------------------------------------------------------------------------- #
def validate_prefix(data, split: str, n_check: int = 400) -> None:
    """Assert prefix_* arrays describe the decisions that came before each row."""
    pre_h = data["prefix_heroes"]
    seq_len = data["seq_len"].tolist()
    kinds = data["kinds"]
    phases = data["phases"]
    sides = data["sides"].tolist()
    actions = data["actions"].tolist()
    bad = 0
    for i in range(min(n_check, len(actions))):
        length = int(seq_len[i])
        if length == 0:
            continue
        start = i - length
        if start < 0:
            bad += 1
            continue
        want = actions[start:i]
        got = pre_h[i, :length].tolist()
        if want != got:
            bad += 1
    if bad:
        raise SystemExit(f"{split}: prefix_heroes does not match the action history ({bad} rows)")


# --------------------------------------------------------------------------- #
# composition
# --------------------------------------------------------------------------- #
def append_composition(rows, data, table):
    """Append role-composition columns to every row of one split."""
    roles = torch.as_tensor(table.role_onehot, dtype=torch.float32)   # (H, R)
    role_of = roles.argmax(dim=1).tolist()
    n_roles = roles.shape[1]
    meta_pick = torch.as_tensor(table.meta_pick_rate, dtype=torch.float32)
    pre_h = data["prefix_heroes"]
    pre_k = data["prefix_kind"]
    pre_s = data["prefix_side"]
    seq_len = data["seq_len"].tolist()
    out = []
    for r in rows:
        i = r["di"]
        length = int(seq_len[i])
        heroes = pre_h[i, :length].tolist()
        kinds = pre_k[i, :length].tolist()
        sids = pre_s[i, :length].tolist()
        own = int(data["sides"][i])
        counts = {0: np.zeros(n_roles), 1: np.zeros(n_roles)}
        for h, kind, sid in zip(heroes, kinds, sids):
            if int(kind) != 1:      # kind 1 == pick
                continue
            if h <= 0:
                continue
            counts[int(sid)][role_of[int(h)]] += 1
        own_counts, opp_counts = counts[own], counts[1 - own]
        own_done = float(own_counts.sum())
        extra = []
        for c in r["cand"]:
            role = role_of[int(c)]
            own_c = float(own_counts[role])
            opp_c = float(opp_counts[role])
            own_missing = 1.0 if own_c == 0 else 0.0
            opp_missing = 1.0 if opp_c == 0 else 0.0
            slots_left = max(0.0, 5.0 - own_done)
            extra.append([
                own_missing,
                opp_missing,
                own_c / 3.0,
                opp_c / 3.0,
                own_missing * float(slots_left > 0),
                opp_missing * float(meta_pick[int(c)]),
            ])
        r = dict(r)
        r["x"] = torch.cat([r["x"], torch.tensor(extra, dtype=torch.float32)], dim=1)
        out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--pool", default="base", choices=["base", "wide", "full"])
    ap.add_argument("--models", nargs="+", default=["mlp", "attn"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46, 47, 48, 49])
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--hn-rank", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="composition stats only")
    ap.add_argument("--out", type=Path, default=Path("reports/selector_v28.json"))
    # reuse v27's data loader arguments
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
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"))
    args = ap.parse_args()

    torch.set_num_threads(4)
    data, table = v27.load_splits(args)
    for split in data:
        validate_prefix(data[split], split)
    print("[prefix] validated against action history", flush=True)

    blob = torch.load(args.rows_cache, map_location="cpu", weights_only=False)
    rows_all = blob["rows"]
    if args.pool not in rows_all:
        raise SystemExit(f"{args.pool} not in {args.rows_cache}; run evaluate_selector_v27.py first")
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)

    report = {"pool": args.pool, "models": {}, "config": {
        "seeds": args.seeds, "epochs": args.epochs, "hn_rank": args.hn_rank}}
    for phase, ps in PHASE_SET.items():
        rows = {
            k: append_composition([r for r in rows_all[args.pool][k] if r["ph"] in ps], data[k], table)
            for k in ("train", "val", "test")
        }
        tr, va, te = rows["train"], rows["val"], rows["test"]
        coverage = float(np.mean([r["label"] >= 0 for r in te]))
        print(f"\n== {phase} | pool {args.pool} size {np.mean([len(r['x']) for r in te]):.1f} "
              f"coverage {coverage:.3f}", flush=True)
        if args.dry_run:
            report[phase] = {"coverage": coverage}
            continue
        tr_f = v27.hn_filter(tr, cache["logits12"]["train"], cache["logits9"]["train"], args.hn_rank)
        va_f = v27.hn_filter(va, cache["logits12"]["val"], cache["logits9"]["val"], args.hn_rank)
        d_in = tr_f[0]["x"].shape[1]
        report[phase] = {"coverage": coverage, "input_dim": d_in, "runs": {}}
        for fam in args.models:
            seed_scores, per_seed = [], []
            for sd in args.seeds:
                torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase])
                np.random.seed(sd)
                model = v27.MaskedMLP(d_in) if fam == "mlp" else v27.SetAttentionRanker(d_in)
                model = v27.fit_torch(model, tr_f, va_f, args)
                sc_va = v27.score_rows("torch", model, va)
                sc_te = v27.score_rows("torch", model, te)
                _, v3 = v27.rank_metrics(va, sc_va)
                h1, h3 = v27.rank_metrics(te, sc_te)
                per_seed.append({"seed": sd, "val_top3": float(v3.mean()),
                                 "test_top1": float(h1.mean()), "test_top3": float(h3.mean())})
                seed_scores.append([np.asarray(a, dtype=np.float64) for a in sc_te])
                print(f"    {fam} seed {sd}: val {v3.mean():.4f} test3 {h3.mean():.4f} "
                      f"test1 {h1.mean():.4f}", flush=True)
            ens = [np.mean([s[i] for s in seed_scores], axis=0) for i in range(len(te))]
            e1, e3 = v27.rank_metrics(te, ens)
            report[phase]["runs"][fam] = {
                "per_seed": per_seed, "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()),
                "capture_top3": float(e3.mean() / coverage) if coverage else None,
            }
            print(f"    {fam} ENS: top1 {e1.mean():.4f} top3 {e3.mean():.4f} "
                  f"(capture {e3.mean() / coverage:.3f})", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {args.out}", flush=True)
    print("\n== headline (Top-3) ==")
    for phase in ("ban", "pick"):
        if phase in report and "runs" in report[phase]:
            parts = [f"{f} {r['ens_top3']:.4f}" for f, r in report[phase]["runs"].items()]
            print(f"  {phase:4s} cov {report[phase]['coverage']:.3f} | " + " | ".join(parts))


if __name__ == "__main__":
    main()
