"""v31: hero capability features from the 赛训 knowledge base.

v28 showed the winning candidate features are the ones that are *independent of
the base models' ranking* (role composition gave +0.93pp).  The knowledge base
carries the same kind of signal one level deeper: 19 binary hero capabilities
(前排/承伤/开团/反开/保护/控制/爆发/持续输出/消耗/机动/切入/清线/带线/续航/推进/支援/入侵/收割/团队增益).

Three feature modes, from safest to richest:

``raw``      the 8 core capability bits of the candidate itself
``own``      raw + "our team lacks capability k AND the candidate provides k"
             for the four structural capabilities (开团/前排/控制/保护)
``own_opp``  own + the same deficit interaction against the opponent, which is
             the ban-side version (deny a capability they still need)

The candidate table is reused from the v27 rows cache, so only the model part
re-runs.  Everything is evaluated on the 2026-10 holdout with a paired bootstrap
against the frozen v25 scorer on the same wide pool, plus a label-shuffle
control so a "gain" cannot come from leakage.

Usage
-----
    python scripts/evaluate_selector_v31_capabilities.py --mode raw --seeds 42 43 44 45
    python scripts/evaluate_selector_v31_capabilities.py --mode own_opp --save-prefix runs/selector_v31_ens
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

PHASES = {"ban": {0, 2}, "pick": {1, 3}}
CORE = ["前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动"]
STRUCT = ["开团", "前排", "控制", "保护"]


def load_caps(path: Path) -> tuple[dict[int, dict[str, float]], list[str]]:
    df = pd.read_csv(path)
    df["hero_id"] = df["hero_id"].astype(int)
    cols = [c for c in df.columns if c in CORE]
    if len(cols) != len(CORE):
        raise SystemExit(f"missing capability columns in {path}: {set(CORE) - set(cols)}")
    table = {
        int(r["hero_id"]): {c: float(r[c]) for c in CORE}
        for _, r in df.iterrows()
    }
    return table, cols


def prefix_picks(data, i):
    """Indices into table.hero_ids of both teams' picks before decision i.

    ``prefix_heroes`` holds *table positions*, not hero ids -- every consumer
    must map through ``table.hero_ids`` before looking up a hero-keyed table.
    """
    n = int(data["seq_len"][i])
    heroes = data["prefix_heroes"][i, :n].tolist()
    kinds = data["prefix_kind"][i, :n].tolist()
    sides = data["prefix_side"][i, :n].tolist()
    own = int(data["sides"][i])
    own_picks = [int(h) for h, k, s in zip(heroes, kinds, sides) if int(k) == 1 and int(s) == own]
    opp_picks = [int(h) for h, k, s in zip(heroes, kinds, sides) if int(k) == 1 and int(s) == 1 - own]
    return own_picks, opp_picks


def append_capabilities(rows, data, table, hero_caps, mode: str):
    hero_id_of = {i: int(h) for i, h in enumerate(table.hero_ids)}
    out = []
    for r in rows:
        i = r["di"]
        own_picks, opp_picks = prefix_picks(data, i)
        own_cov = {k: 0.0 for k in STRUCT}
        opp_cov = {k: 0.0 for k in STRUCT}
        for pos in own_picks:
            c = hero_caps.get(hero_id_of.get(pos))
            if c:
                for k in STRUCT:
                    own_cov[k] = max(own_cov[k], c[k])
        for pos in opp_picks:
            c = hero_caps.get(hero_id_of.get(pos))
            if c:
                for k in STRUCT:
                    opp_cov[k] = max(opp_cov[k], c[k])

        extra = []
        for c in r["cand"]:
            hid = hero_id_of[int(c)]
            caps = hero_caps.get(hid, {k: 0.0 for k in CORE})
            row = [caps[k] for k in CORE]
            if mode in ("own", "own_opp"):
                row += [(1.0 - own_cov[k]) * caps[k] for k in STRUCT]
            if mode == "own_opp":
                row += [(1.0 - opp_cov[k]) * caps[k] for k in STRUCT]
            extra.append(row)
        r = dict(r)
        r["x"] = torch.cat([r["x"], torch.tensor(extra, dtype=torch.float32)], dim=1)
        out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="raw", choices=["raw", "own", "own_opp"])
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--pool", default="wide", choices=["base", "wide", "full"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46, 47, 48, 49])
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--label-shuffle", action="store_true")
    ap.add_argument("--save-prefix", type=Path, default=None)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"))
    ap.add_argument("--ref-ban", type=Path, default=Path("runs/selector_v25_ens_ban.pt"))
    ap.add_argument("--ref-pick", type=Path, default=Path("runs/selector_v25_ens_pick.pt"))
    ap.add_argument("--out", type=Path, default=Path("reports/selector_v31_capabilities.json"))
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
    hero_caps, _cols = load_caps(args.caps)
    print(f"[caps] mode={args.mode} heroes={len(hero_caps)} core={len(CORE)}", flush=True)

    report = {"mode": args.mode, "pool": args.pool, "seeds": args.seeds,
              "label_shuffle": args.label_shuffle, "phases": {}}

    for phase, ps in PHASES.items():
        rows = {k: [r for r in rows_all[args.pool][k] if r["ph"] in ps]
                for k in ("train", "val", "test")}
        rows = {k: append_composition(v, data[k], table) for k, v in rows.items()}
        # reference must see the original 44-column layout, so score it first
        ref_models, d_ref = v27.load_ref_features(
            args.ref_ban if phase == "ban" else args.ref_pick
        )
        r1, r3 = v27.rank_metrics(rows["test"],
                                  v27.score_ref(ref_models, rows["test"], d_ref))
        # deployed convention: ban keeps the player dims, pick drops them
        if phase == "pick":
            rows = {k: v27.drop_player(v, 6) for k, v in rows.items()}
        rows = {k: append_capabilities(v, data[k], table, hero_caps, args.mode)
                for k, v in rows.items()}
        tr, va, te = rows["train"], rows["val"], rows["test"]

        if args.label_shuffle:
            rng = np.random.default_rng(999)
            tr = [({**r, "label": int(rng.integers(0, len(r["cand"])))} if r["label"] >= 0 else r)
                  for r in tr]

        coverage = float(np.mean([r["label"] >= 0 for r in te]))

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
            "arch": arch, "input_dim": d_in, "n_test": len(te), "coverage": coverage,
            "ref_v25": {"top1": float(r1.mean()), "top3": float(r3.mean())},
            "per_seed": per_seed,
            "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()),
            "paired_top3_vs_ref": v27.paired_delta(r3, e3),
        }
        report["phases"][phase] = entry
        print(f"  [{phase}] ENS top1 {e1.mean():.4f} top3 {e3.mean():.4f} "
              f"(ref {r3.mean():.4f}, {entry['paired_top3_vs_ref']['delta']*100:+.2f}pp "
              f"CI[{entry['paired_top3_vs_ref']['ci95'][0]*100:+.2f},"
              f"{entry['paired_top3_vs_ref']['ci95'][1]*100:+.2f}])", flush=True)

        if args.save_prefix is not None and not args.label_shuffle:
            out = Path(f"{args.save_prefix}_{phase}.pt")
            torch.save({
                "state_dicts": state_dicts, "input_dim": d_in, "arch": arch,
                "pool": args.pool, "pool_topk": v27.POOL_K[args.pool],
                "composition": True, "capabilities": args.mode,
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
