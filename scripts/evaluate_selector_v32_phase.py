"""Selector v32: hero phase-strength features from 91m (2026-10 holdout).

Motivation
----------
v28/v29 showed the selector only gains from signals that are *independent of the
two base models' ranking*: role composition bought +0.93pp, the KB capability
bits (v31, ``raw`` mode) bought roughly nothing over v29.  A coach's draft is
also a bet on **when the lineup wins**: an early-game comp must ban the
opponent's late insurance, a scaling comp must survive the first 12 minutes.

91m publishes per-hero win rates conditioned on game length (see
``build_phase_prior.py``): 前期 <12min / 中期 12-18min / 后期 >18min.  We turn
that into two baseline-free hero traits:

    scale       late minus early win rate (late-scaling trait)
    mid_curve   mid win rate minus the early/late average (mid-game spike)

and then into candidate features that depend on the *draft prefix*:

    sc, mc                          static hero traits
    sc - own_sc, mc - own_mc        how much the candidate shifts our profile
    sc * own_sc, mc * own_mc        coherence with what we already picked
    sc * opp_sc, mc * opp_mc        counter / denial against their profile

``own_*`` are means over our picks so far, ``opp_*`` over the opponent's picks.
The prefix arrays store hero *indices* into ``table.hero_ids`` (this was the bug
that silently zeroed v31's own/own_opp interactions); every lookup here maps
index -> hero id first.

Protocol
--------
Same as v31: 2026-08 train / 2026-09 val / 2026-10 test, wide pool, the cached
v27 candidate rows, 4 seeds, paired bootstrap against (a) the frozen v25 scorer
and (b) the frozen v31-raw checkpoints when present.  ``--label-shuffle``
permutes the hero -> phase-trait mapping and is the leakage control: the 91m
snapshot is current (2026-11-09), so a real gain must come from the hero
assignment, not from "any extra column helps".

Usage
-----
    python -I scripts/evaluate_selector_v32_phase.py --arms traits profile
    python -I scripts/evaluate_selector_v32_phase.py --arms profile --label-shuffle
    python -I scripts/evaluate_selector_v32_phase.py --arms caps_profile --save-prefix runs/selector_v32_ens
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
from evaluate_selector_v31_capabilities import append_capabilities, load_caps  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


# --------------------------------------------------------------------------- #
# phase prior + features
# --------------------------------------------------------------------------- #
def load_phase_prior(path: Path) -> dict[int, tuple[float, float]]:
    z = np.load(path)
    return {
        int(h): (float(s), float(m))
        for h, s, m in zip(z["hero_ids"], z["scale_z"], z["mid_curve_z"])
    }


def shuffle_prior(prior: dict[int, tuple[float, float]], seed: int = 999) -> dict[int, tuple[float, float]]:
    keys = sorted(prior)
    vals = [prior[k] for k in keys]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(keys))
    return {k: vals[int(p)] for k, p in zip(keys, perm)}


def _clip(x: float) -> float:
    return float(np.clip(x, -3.0, 3.0))


def append_phase(rows, data, table, prior: dict[int, tuple[float, float]], mode: str):
    """Append phase-trait columns to every row of one split.

    ``prefix_heroes`` are indices into ``table.hero_ids`` -- map to hero id
    before touching the prior (v31 looked up the index directly and its
    own/own_opp columns were all zero as a result).
    """
    hero_ids = [int(h) for h in table.hero_ids]
    pre_h = data["prefix_heroes"]
    pre_k = data["prefix_kind"]
    pre_s = data["prefix_side"]
    seq_len = data["seq_len"].tolist()
    sides = data["sides"].tolist()
    zeros = (0.0, 0.0)
    out = []
    for r in rows:
        i = r["di"]
        n = int(seq_len[i])
        own = int(sides[i])
        own_vals, opp_vals = [], []
        for h, kind, sid in zip(
            pre_h[i, :n].tolist(), pre_k[i, :n].tolist(), pre_s[i, :n].tolist()
        ):
            if int(kind) != 1:      # kind 1 == pick
                continue
            hid = hero_ids[int(h)]
            val = prior.get(hid, zeros)
            (own_vals if int(sid) == own else opp_vals).append(val)

        def mean(vals: list[tuple[float, float]], field: int) -> float:
            return float(np.mean([v[field] for v in vals])) if vals else 0.0

        own_sc = mean(own_vals, 0)
        own_mc = mean(own_vals, 1)
        opp_sc = mean(opp_vals, 0)
        opp_mc = mean(opp_vals, 1)

        extra = []
        for c in r["cand"]:
            hid = hero_ids[int(c)]
            sc, mc = prior.get(hid, zeros)
            sc, mc = _clip(sc), _clip(mc)
            if mode == "traits":
                extra.append([sc, mc])
            else:
                extra.append(
                    [
                        sc, mc,
                        sc - own_sc, mc - own_mc,
                        sc * own_sc, mc * own_mc,
                        sc * opp_sc, mc * opp_mc,
                    ]
                )
        r = dict(r)
        r["x"] = torch.cat([r["x"], torch.tensor(extra, dtype=torch.float32)], dim=1)
        out.append(r)
    return out


# --------------------------------------------------------------------------- #
# frozen v31-raw reference
# --------------------------------------------------------------------------- #
def score_v31(path: Path, rows, phase: str) -> np.ndarray | None:
    if not path.exists():
        return None
    blob = torch.load(path, map_location="cpu", weights_only=False)
    d_in = int(blob["input_dim"])
    models = []
    for sd in blob["state_dicts"]:
        m = v27.SetAttentionRanker(d_in) if blob.get("arch") == "attn" else v27.MaskedMLP(d_in)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    x, _y, pad = v27.pack(rows)
    with torch.no_grad():
        s = torch.stack([m(x[:, :, :d_in], pad) for m in models]).mean(0).numpy()
    return v27.split_packed(s, rows)


def build_rows(rows_all, data, table, ps, phase: str, use_caps: bool, caps, use_phase: bool,
               prior, phase_mode: str):
    rows = [r for r in rows_all if r["ph"] in ps]
    rows = append_composition(rows, data, table)
    if phase == "pick":
        rows = v27.drop_player(rows, 6)
    if use_caps:
        rows = append_capabilities(rows, data, table, caps, "raw")
    if use_phase:
        rows = append_phase(rows, data, table, prior, phase_mode)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", nargs="+", default=["traits", "profile"],
                    choices=["traits", "profile", "caps_profile"])
    ap.add_argument("--pool", default="wide", choices=["base", "wide", "full"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--label-shuffle", action="store_true",
                    help="permute hero -> phase traits (leakage control)")
    ap.add_argument("--save-prefix", type=Path, default=None)
    ap.add_argument("--phase-prior", type=Path, default=Path("data/processed/91m/phase_prior.npz"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"))
    ap.add_argument("--ref-ban", type=Path, default=Path("runs/selector_v25_ens_ban.pt"))
    ap.add_argument("--ref-pick", type=Path, default=Path("runs/selector_v25_ens_pick.pt"))
    ap.add_argument("--v31-ban", type=Path, default=Path("runs/selector_v31raw_ens_ban.pt"))
    ap.add_argument("--v31-pick", type=Path, default=Path("runs/selector_v31raw_ens_pick.pt"))
    ap.add_argument("--out", type=Path, default=Path("reports/selector_v32_phase.json"))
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
    if args.pool not in rows_all:
        raise SystemExit(f"{args.pool} not in rows cache")
    prior = load_phase_prior(args.phase_prior)
    if args.label_shuffle:
        prior = shuffle_prior(prior)
    caps, _ = load_caps(args.caps)
    print(f"[v32] prior heroes={len(prior)} shuffle={args.label_shuffle} arms={args.arms}", flush=True)

    report = {
        "pool": args.pool, "seeds": args.seeds, "label_shuffle": args.label_shuffle,
        "phase_prior": str(args.phase_prior), "phases": {},
    }

    for phase, ps in PHASES.items():
        test_ref = [r for r in rows_all[args.pool]["test"] if r["ph"] in ps]
        # v25 needs the untouched 44-column layout
        ref_models, d_ref = v27.load_ref_features(args.ref_ban if phase == "ban" else args.ref_pick)
        r_ref = v27.score_ref(ref_models, test_ref, d_ref)
        ref_h1, ref_h3 = v27.rank_metrics(test_ref, r_ref)

        v31_rows = build_rows(rows_all[args.pool]["test"], data["test"], table, ps, phase,
                              use_caps=True, caps=caps, use_phase=False, prior=None, phase_mode="")
        v31_scores = score_v31(args.v31_ban if phase == "ban" else args.v31_pick, v31_rows, phase)
        v31_h1 = v31_h3 = None
        if v31_scores is not None:
            v31_h1, v31_h3 = v27.rank_metrics(v31_rows, v31_scores)
            print(f"[{phase}] v31raw top3 {v31_h3.mean():.4f} (ref v25 {ref_h3.mean():.4f})", flush=True)

        entry = {"n_test": len(test_ref), "ref_v25": {
            "top1": float(ref_h1.mean()), "top3": float(ref_h3.mean())}, "arms": {}}
        if v31_h3 is not None:
            entry["v31raw"] = {"top1": float(v31_h1.mean()), "top3": float(v31_h3.mean())}

        for arm in args.arms:
            use_caps = arm == "caps_profile"
            mode = "traits" if arm == "traits" else "profile"
            rows = {
                k: build_rows(rows_all[args.pool][k], data[k], table, ps, phase,
                              use_caps=use_caps, caps=caps, use_phase=True, prior=prior,
                              phase_mode=mode)
                for k in ("train", "val", "test")
            }
            tr, va, te = rows["train"], rows["val"], rows["test"]
            d_in = tr[0]["x"].shape[1]
            arch = "attn" if phase == "ban" else "mlp"
            state_dicts, per_seed, all_scores = [], [], []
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
                print(f"  [{phase}/{arm}] seed {sd}: val {v3.mean():.4f} test3 {h3.mean():.4f}",
                      flush=True)

            x, _y, pad = v27.pack(te)
            with torch.no_grad():
                for sd_dict in state_dicts:
                    m = v27.SetAttentionRanker(d_in) if arch == "attn" else v27.MaskedMLP(d_in)
                    m.load_state_dict(sd_dict)
                    m.eval()
                    all_scores.append(v27.split_packed(m(x, pad).numpy(), te))
            ens = [np.mean([s[i] for s in all_scores], axis=0) for i in range(len(te))]
            e1, e3 = v27.rank_metrics(te, ens)
            arm_entry = {
                "input_dim": d_in, "arch": arch, "per_seed": per_seed,
                "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()),
                "paired_vs_v25": v27.paired_delta(ref_h3, e3),
            }
            if v31_h3 is not None and len(te) == len(v31_rows):
                arm_entry["paired_vs_v31raw"] = v27.paired_delta(v31_h3, e3)
            entry["arms"][arm] = arm_entry
            print(f"  [{phase}/{arm}] ENS top1 {e1.mean():.4f} top3 {e3.mean():.4f} "
                  f"| vs v25 {arm_entry['paired_vs_v25']['delta']*100:+.2f}pp"
                  + (f" | vs v31 {arm_entry['paired_vs_v31raw']['delta']*100:+.2f}pp"
                     if "paired_vs_v31raw" in arm_entry else ""), flush=True)

            if args.save_prefix is not None and not args.label_shuffle:
                out = Path(f"{args.save_prefix}_{arm}_{phase}.pt")
                torch.save({
                    "state_dicts": state_dicts, "input_dim": d_in, "arch": arch,
                    "pool": args.pool, "pool_topk": v27.POOL_K[args.pool],
                    "composition": True, "capabilities": "raw" if use_caps else None,
                    "phase_features": mode, "phase_prior": str(args.phase_prior),
                    "use_player": phase != "pick", "use_freq": False, "phase": phase,
                    "seeds": per_seed, "ensemble_top1": float(e1.mean()),
                    "ensemble_top3": float(e3.mean()),
                }, out)
                print(f"  [save] {out}", flush=True)
        report["phases"][phase] = entry

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {args.out}", flush=True)


if __name__ == "__main__":
    main()
