"""v34: capability scarcity / supply-side denial (the FCA "substitute" idea).

v31 added the eight raw capability bits and the ban head gained +3.6pp on the
November forward.  What it did *not* have is the supply side: how many heroes can
still do this job?  Banning the only engage support in the pool is worth more
than banning one of six.

For each hero h with capability set C(h) and role r(h):

    supply[k][r] = |{h' : r(h')=r, k in C(h')}|
    scarcity(h)  = mean_{k in C(h)} 1 / supply[k][r(h)]
    denial(h)    = max_{k in C(h) and opponent lacks k} scarcity(h)

The three candidate features are ``scarcity``, the denial value against our own
gaps, and the denial value against the opponent's gaps.  They are independent of
both base models and of the raw capability bits v31 already used.

Control: identical rows and seeds against the frozen v31raw checkpoints (which
saw the same rows minus the three scarcity columns), paired bootstrap.

Usage
-----
    python scripts/evaluate_selector_v34_scarcity.py --seeds 42 43 44 45
"""

from __future__ import annotations
import os

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_selector_v27 as v27  # noqa: E402
from evaluate_selector_v28 import append_composition  # noqa: E402
from evaluate_selector_v31_capabilities import append_capabilities, load_caps  # noqa: E402
from evaluate_selector_v33_exchange import score_frozen  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


def build_supply(caps: dict[int, dict[str, float]], role_of: dict[int, str],
                 cap_dims: list[str]) -> dict[str, dict[str, int]]:
    supply: dict[str, dict[str, int]] = {d: {} for d in cap_dims}
    for hid, bits in caps.items():
        role = role_of.get(hid)
        if role is None:
            continue
        for d in cap_dims:
            if bits.get(d, 0.0) >= 0.5:
                supply[d][role] = supply[d].get(role, 0) + 1
    return supply


def append_scarcity(rows, data, table, caps, cap_dims, supply, role_of):
    hero_id_of = {i: int(h) for i, h in enumerate(table.hero_ids)}
    out = []
    for r in rows:
        i = r["di"]
        n = int(data["seq_len"][i])
        heroes = data["prefix_heroes"][i, :n].tolist()
        kinds = data["prefix_kind"][i, :n].tolist()
        sides = data["prefix_side"][i, :n].tolist()
        own = int(data["sides"][i])
        own_cov: set[str] = set()
        opp_cov: set[str] = set()
        for h, k, s in zip(heroes, kinds, sides):
            if int(k) != 1:
                continue
            bits = caps.get(hero_id_of.get(int(h)))
            if not bits:
                continue
            got = {d for d in cap_dims if bits.get(d, 0.0) >= 0.5}
            if int(s) == own:
                own_cov |= got
            else:
                opp_cov |= got
        extra = []
        for c in r["cand"]:
            hid = hero_id_of[int(c)]
            bits = caps.get(hid, {})
            role = role_of.get(hid, "")
            have = [d for d in cap_dims if bits.get(d, 0.0) >= 0.5]
            if not have:
                extra.append([0.0, 0.0, 0.0])
                continue
            inv = [1.0 / max(supply[d].get(role, 1), 1) for d in have]
            scarcity = float(np.mean(inv))
            own_gap = [scarcity for d in have if d not in own_cov]
            opp_gap = [scarcity for d in have if d not in opp_cov]
            extra.append([scarcity, max(own_gap) if own_gap else 0.0,
                          max(opp_gap) if opp_gap else 0.0])
        r = dict(r)
        r["x"] = torch.cat([r["x"], torch.tensor(extra, dtype=torch.float32)], dim=1)
        out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    ap.add_argument("--pool", default="wide", choices=["base", "wide", "full"])
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--save-prefix", type=Path, default=None)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"))
    ap.add_argument("--ref-ban", type=Path, default=Path("runs/selector_v25_ens_ban.pt"))
    ap.add_argument("--ref-pick", type=Path, default=Path("runs/selector_v25_ens_pick.pt"))
    ap.add_argument("--v31-ban", type=Path, default=Path("runs/selector_v31raw_ens_ban.pt"))
    ap.add_argument("--v31-pick", type=Path, default=Path("runs/selector_v31raw_ens_pick.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--roles", type=Path, default=Path("data/kb/hero_roles_133.csv"))
    ap.add_argument("--out", type=Path, default=Path("reports/selector_v34_scarcity.json"))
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
    caps, cap_dims = load_caps(args.caps)
    roles = pd.read_csv(args.roles)
    role_of = {int(r["hero_id"]): str(r["train_role"]) for _, r in roles.iterrows()}
    supply = build_supply(caps, role_of, cap_dims)
    print(f"[scarcity] heroes={len(caps)} dims={len(cap_dims)} roles={len(set(role_of.values()))}")
    for d in ("开团", "控制", "前排"):
        if d in supply:
            print(f"  supply[{d}] = {dict(sorted(supply[d].items()))}")

    report = {"pool": args.pool, "seeds": args.seeds, "caps_dims": cap_dims, "phases": {}}
    for phase, ps in PHASES.items():
        rows = {k: [r for r in rows_all[args.pool][k] if r["ph"] in ps]
                for k in ("train", "val", "test")}
        rows = {k: append_composition(v, data[k], table) for k, v in rows.items()}
        ref_sc = score_frozen(args.ref_ban if phase == "ban" else args.ref_pick, rows["test"])
        r1, r3 = v27.rank_metrics(rows["test"], ref_sc)
        if phase == "pick":
            rows = {k: v27.drop_player(v, 6) for k, v in rows.items()}
        rows = {k: append_capabilities(v, data[k], table, caps, "raw") for k, v in rows.items()}
        v31_sc = score_frozen(args.v31_ban if phase == "ban" else args.v31_pick, rows["test"])
        w1, w3 = v27.rank_metrics(rows["test"], v31_sc)
        rows = {k: append_scarcity(v, data[k], table, caps, cap_dims, supply, role_of)
                for k, v in rows.items()}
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
            "arch": arch, "input_dim": d_in,
            "ref_v25_top3": float(r3.mean()), "v31raw_top3": float(w3.mean()),
            "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()),
            "paired_vs_v25": v27.paired_delta(r3, e3),
            "paired_vs_v31": v27.paired_delta(w3, e3),
            "per_seed": per_seed,
        }
        report["phases"][phase] = entry
        print(f"  [{phase}] ENS {e3.mean():.4f} | v25 {r3.mean():.4f} "
              f"({entry['paired_vs_v25']['delta']*100:+.2f}pp) | v31raw {w3.mean():.4f} "
              f"({entry['paired_vs_v31']['delta']*100:+.2f}pp)", flush=True)
        if args.save_prefix is not None:
            out = Path(f"{args.save_prefix}_{phase}.pt")
            torch.save({
                "state_dicts": state_dicts, "input_dim": d_in, "arch": arch,
                "pool": args.pool, "pool_topk": v27.POOL_K[args.pool],
                "composition": True, "capabilities": "raw", "scarcity": True,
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
