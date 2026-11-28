"""C: exchangeability augmentation for same-team consecutive picks.

The 2023 JIT paper on Dota2 drafting reports that heroes chosen at *adjacent*
draft steps by the same team are exchangeable: the permutation test between
adjacent steps gives P > 0.05, and they use swapping as data augmentation.

Our training set is 2,300 decisions, so anything that doubles the information in
the same-team bundles is worth testing.  Only one direction is valid:

    at state i (both heroes still available) the coach could take either a or b;
    at state i+1 (a already taken) only b is possible.

So we duplicate row i with the *other* bundle member as the target, and leave
row i+1 untouched.  The feature vector of row i is still exactly correct -- it
describes the state before either pick -- which is why this is cheap: no base
model forward passes are needed.

Control: the identical pipeline without augmentation is scored from the frozen
v31raw checkpoints, and every gain is a paired bootstrap over the same rows.

Usage
-----
    python scripts/evaluate_selector_v33_exchange.py --seeds 42 43 44 45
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


def exchange_pairs(data) -> dict[int, int]:
    """decision index -> the other member of its same-team consecutive pick bundle."""
    kinds = data["kinds"]
    sides = data["sides"].tolist()
    series = list(data["series_ids"])
    games = list(data["game_nos"])
    pairs: dict[int, int] = {}
    for i in range(len(kinds) - 1):
        if (series[i], games[i]) != (series[i + 1], games[i + 1]):
            continue
        if kinds[i] == "pick" and kinds[i + 1] == "pick" and sides[i] == sides[i + 1]:
            pairs[i] = i + 1
    return pairs


def augment(rows, data, split: str) -> tuple[list, int]:
    """Duplicate bundle-first rows with the partner hero as target."""
    pairs = exchange_pairs(data)
    actions = data["actions"].tolist()
    extra, n_aug = [], 0
    for r in rows:
        j = pairs.get(r["di"])
        if j is None or r["label"] < 0:
            continue
        alt = int(actions[j])
        if alt in r["cand"]:
            dup = dict(r)
            dup["label"] = r["cand"].index(alt)
            extra.append(dup)
            n_aug += 1
    return rows + extra, n_aug


def score_frozen(path: Path, rows, d_ref_unused=None):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    d = int(blob["input_dim"])
    arch = blob.get("arch", "mlp")
    x, _y, pad = v27.pack(rows)
    with torch.no_grad():
        scores = []
        for sd in blob["state_dicts"]:
            m = v27.SetAttentionRanker(d) if arch == "attn" else v27.MaskedMLP(d)
            m.load_state_dict(sd)
            m.eval()
            scores.append(v27.split_packed(m(x[:, :, :d], pad).numpy(), rows))
    return [np.mean([s[i] for s in scores], axis=0) for i in range(len(rows))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    ap.add_argument("--pool", default="wide", choices=["base", "wide", "full"])
    ap.add_argument("--caps-mode", default="raw", choices=["none", "raw"])
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--augment", type=int, default=1, choices=[0, 1])
    ap.add_argument("--save-prefix", type=Path, default=None)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"))
    ap.add_argument("--ref-ban", type=Path, default=Path("runs/selector_v25_ens_ban.pt"))
    ap.add_argument("--ref-pick", type=Path, default=Path("runs/selector_v25_ens_pick.pt"))
    ap.add_argument("--v31-ban", type=Path, default=Path("runs/selector_v31raw_ens_ban.pt"))
    ap.add_argument("--v31-pick", type=Path, default=Path("runs/selector_v31raw_ens_pick.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--out", type=Path, default=Path("reports/selector_v33_exchange.json"))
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
    hero_caps, _ = load_caps(args.caps)

    report = {"pool": args.pool, "caps_mode": args.caps_mode, "augment": bool(args.augment),
              "seeds": args.seeds, "phases": {}}

    for phase, ps in PHASES.items():
        rows = {k: [r for r in rows_all[args.pool][k] if r["ph"] in ps]
                for k in ("train", "val", "test")}
        # layout order matters: composition must be the trailing block when the
        # 20 player dims are dropped, so append capabilities only afterwards.
        rows = {k: append_composition(v, data[k], table) for k, v in rows.items()}
        ref_sc = score_frozen(args.ref_ban if phase == "ban" else args.ref_pick, rows["test"])
        r1, r3 = v27.rank_metrics(rows["test"], ref_sc)

        if phase == "pick":
            rows = {k: v27.drop_player(v, 6) for k, v in rows.items()}
        if args.caps_mode != "none":
            rows = {k: append_capabilities(v, data[k], table, hero_caps, args.caps_mode)
                    for k, v in rows.items()}
        v31_sc = score_frozen(args.v31_ban if phase == "ban" else args.v31_pick, rows["test"])
        w1, w3 = v27.rank_metrics(rows["test"], v31_sc)

        n_aug = 0
        if args.augment:
            rows["train"], n_aug = augment(rows["train"], data["train"], "train")
        tr, va, te = rows["train"], rows["val"], rows["test"]

        arch = "attn" if phase == "ban" else "mlp"
        d_in = tr[0]["x"].shape[1]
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
            print(f"  [{phase}] seed {sd}: val {v3.mean():.4f} test3 {h3.mean():.4f}", flush=True)

        x, _y, pad = v27.pack(te)
        with torch.no_grad():
            for sd_dict in state_dicts:
                m = v27.SetAttentionRanker(d_in) if arch == "attn" else v27.MaskedMLP(d_in)
                m.load_state_dict(sd_dict)
                m.eval()
                all_scores.append(v27.split_packed(m(x, pad).numpy(), te))
        ens = [np.mean([s[i] for s in all_scores], axis=0) for i in range(len(te))]
        e1, e3 = v27.rank_metrics(te, ens)

        entry = {
            "arch": arch, "input_dim": d_in, "n_train": len(tr), "n_augmented": n_aug,
            "ref_v25": {"top1": float(r1.mean()), "top3": float(r3.mean())},
            "v31raw": {"top1": float(w1.mean()), "top3": float(w3.mean())},
            "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()),
            "paired_top3_vs_v25": v27.paired_delta(r3, e3),
            "paired_top3_vs_v31": v27.paired_delta(w3, e3),
            "per_seed": per_seed,
        }
        report["phases"][phase] = entry
        print(f"  [{phase}] ENS top3 {e3.mean():.4f} | v25 {r3.mean():.4f} "
              f"({entry['paired_top3_vs_v25']['delta']*100:+.2f}pp) | "
              f"v31raw {w3.mean():.4f} ({entry['paired_top3_vs_v31']['delta']*100:+.2f}pp)", flush=True)

        if args.save_prefix is not None:
            out = Path(f"{args.save_prefix}_{phase}.pt")
            torch.save({
                "state_dicts": state_dicts, "input_dim": d_in, "arch": arch,
                "pool": args.pool, "pool_topk": v27.POOL_K[args.pool],
                "composition": True, "capabilities": None if args.caps_mode == "none" else args.caps_mode,
                "use_player": phase != "pick", "use_freq": False,
                "phase": phase, "seeds": per_seed,
                "ensemble_top1": float(e1.mean()), "ensemble_top3": float(e3.mean()),
            }, out)
            print(f"  [save] {out}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {args.out}")


if __name__ == "__main__":
    main()
