"""Freeze the v27/v28 winners and measure the paired gain over deployed v25.

Winning configuration from the v27 (ranker) and v28 (composition features) sweeps:

    ban  : candidate self-attention, wide pool (top-15 union), role composition
    pick : masked-loss MLP,             wide pool,                 role composition

Both phases beat the frozen v25 deployment ensemble on the 2026-10 holdout.  This
script is the single source of truth for that claim, because it scores the
reference and the new model **on the identical candidate rows**, giving a true
paired bootstrap instead of two independently computed percentages.

It also writes the deployment checkpoints.  Contract is a superset of
``freeze_selector_v25.py``: ``state_dicts`` / ``input_dim`` / ``norms`` plus the
new keys ``arch`` ("mlp" | "attn"), ``pool``, ``pool_topk`` and
``composition`` (whether the six role-composition columns are appended).

Usage
-----
    python scripts/freeze_selector_v29.py
    python scripts/freeze_selector_v29.py --pick-arch attn      # ablation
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

PHASES = {"ban": {0, 2}, "pick": {1, 3}}




def score_ref(models, rows, d_ref):
    x, _y, pad = v27.pack(rows)
    with torch.no_grad():
        s = torch.stack([m(x[:, :, :d_ref], pad) for m in models]).mean(0).numpy()
    return v27.split_packed(s, rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ban-arch", default="attn", choices=["mlp", "attn"])
    ap.add_argument("--pick-arch", default="mlp", choices=["mlp", "attn"])
    ap.add_argument("--pool", default="wide", choices=["base", "wide", "full"])
    ap.add_argument("--composition", type=int, default=1, choices=[0, 1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46, 47, 48, 49])
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--hn-rank", type=int, default=0)
    ap.add_argument("--only", default="both", choices=["both", "ban", "pick"])
    ap.add_argument("--pick-drop-player", action="store_true",
                    help="drop the 20 player-pool dims from the pick head (Nov lineups are missing)")
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"))
    ap.add_argument("--ref-ban", type=Path, default=Path("runs/selector_v25_ens_ban.pt"))
    ap.add_argument("--ref-pick", type=Path, default=Path("runs/selector_v25_ens_pick.pt"))
    ap.add_argument("--out-prefix", type=Path, default=Path("runs/selector_v29_ens"))
    ap.add_argument("--report", type=Path, default=Path("reports/selector_v29_ensemble.json"))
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

    def norm(t):
        x = t.numpy().astype(np.float64)
        return {"mean": float(x.mean()), "std": float(x.std() + 1e-6)}

    # NOTE: ``cache["rel"]`` is already dataset-z-scored, so taking its statistics
    # yields (0, 1) -- and the serve runtime would then feed the *raw* prior at the
    # wrong scale (this was a real serve/offline skew, fixed in fix_relation_norms.py).
    # Compute the constants from the raw priors instead.
    from fix_relation_norms import raw_relation_prior  # noqa: E402
    from evaluate_camp_relation_prior import load_relation_matrices  # noqa: E402
    import pandas as pd  # noqa: E402

    heroes = pd.read_parquet("data/processed/heroes.parquet")
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    counter, duo, trio, _ = load_relation_matrices(
        Path("data/processed/camp_hero_relations_ui.jsonl"), table.hero_ids, name_to_id)
    raw_rel = np.concatenate([raw_relation_prior(data[k], counter, duo, trio, 0.5, 0.0).reshape(-1)
                              for k in data]).astype(np.float64)
    from evaluate_camp_relation_prior import ban_relation_prior  # noqa: E402
    raw_ban = np.concatenate([ban_relation_prior(data[k], counter, duo, 1.0).reshape(-1)
                              for k in data]).astype(np.float64)
    norms = {
        "rel": {"mean": float(raw_rel.mean()), "std": float(raw_rel.std() + 1e-6)},
        "banrel": {"mean": float(raw_ban.mean()), "std": float(raw_ban.std() + 1e-6)},
    }
    print(f"[norms] rel={norms['rel']} banrel={norms['banrel']}", flush=True)
    report = {"config": {
        "pool": args.pool, "composition": bool(args.composition),
        "ban_arch": args.ban_arch, "pick_arch": args.pick_arch,
        "seeds": args.seeds, "hn_rank": args.hn_rank,
    }, "norms": norms, "phases": {}}

    for phase, ps in PHASES.items():
        if args.only != "both" and args.only != phase:
            continue
        arch = args.ban_arch if phase == "ban" else args.pick_arch
        rows = {
            k: [r for r in rows_all[args.pool][k] if r["ph"] in ps]
            for k in ("train", "val", "test")
        }
        if args.composition:
            rows = {k: append_composition(v, data[k], table) for k, v in rows.items()}
        coverage = float(np.mean([r["label"] >= 0 for r in rows["test"]]))

        # reference scored on the full feature layout (before any dim dropping)
        ref_models, d_ref = v27.load_ref_features(args.ref_ban if phase == "ban" else args.ref_pick)
        r1, r3 = v27.rank_metrics(rows["test"], v27.score_ref(ref_models, rows["test"], d_ref))

        use_player = not (phase == "pick" and args.pick_drop_player)
        if not use_player:
            rows = {k: v27.drop_player(v, 6 if args.composition else 0) for k, v in rows.items()}
            print(f"[{phase}] dropped 20 player dims "
                  f"(new input_dim {rows['train'][0]['x'].shape[1]})", flush=True)
        tr, va, te = rows["train"], rows["val"], rows["test"]

        tr_f = v27.hn_filter(tr, cache["logits12"]["train"], cache["logits9"]["train"], args.hn_rank)
        va_f = v27.hn_filter(va, cache["logits12"]["val"], cache["logits9"]["val"], args.hn_rank)
        d_in = tr_f[0]["x"].shape[1]

        state_dicts, per_seed, all_scores = [], [], []
        for sd in args.seeds:
            torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase])
            np.random.seed(sd)
            model = v27.MaskedMLP(d_in) if arch == "mlp" else v27.SetAttentionRanker(d_in)
            model = v27.fit_torch(model, tr_f, va_f, args)
            _, v3 = v27.rank_metrics(va, v27.score_rows("torch", model, va))
            h1, h3 = v27.rank_metrics(te, v27.score_rows("torch", model, te))
            state_dicts.append(copy.deepcopy(model.state_dict()))
            per_seed.append({"seed": sd, "val_top3": float(v3.mean()),
                             "test_top1": float(h1.mean()), "test_top3": float(h3.mean())})
            print(f"[{phase}] seed {sd}: val {v3.mean():.4f} test1 {h1.mean():.4f} "
                  f"test3 {h3.mean():.4f}", flush=True)

        x, _y, pad = v27.pack(te)
        with torch.no_grad():
            for sd_dict in state_dicts:
                m = v27.MaskedMLP(d_in) if arch == "mlp" else v27.SetAttentionRanker(d_in)
                m.load_state_dict(sd_dict)
                m.eval()
                all_scores.append(v27.split_packed(m(x, pad).numpy(), te))
        ens = [np.mean([s[i] for s in all_scores], axis=0) for i in range(len(te))]
        e1, e3 = v27.rank_metrics(te, ens)

        # probability-mean ensemble control
        prob = []
        for i in range(len(te)):
            ps_ = []
            for s in all_scores:
                v = s[i]
                p = np.exp(v - v.max())
                ps_.append(p / p.sum())
            prob.append(np.mean(ps_, axis=0))
        b1, b3 = v27.rank_metrics(te, prob)

        entry = {
            "arch": arch, "pool": args.pool, "composition": bool(args.composition),
            "use_player": use_player,
            "input_dim": d_in, "n_test": len(te), "coverage": coverage,
            "ref_v25": {"top1": float(r1.mean()), "top3": float(r3.mean())},
            "per_seed": per_seed,
            "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()),
            "ens_capture_top3": float(e3.mean() / coverage) if coverage else None,
            "probens_top1": float(b1.mean()), "probens_top3": float(b3.mean()),
            "paired_top3_vs_ref": v27.paired_delta(r3, e3),
            "paired_top1_vs_ref": v27.paired_delta(r1, e1),
        }
        report["phases"][phase] = entry

        out = Path(f"{args.out_prefix}_{phase}.pt")
        torch.save({
            "state_dicts": state_dicts, "input_dim": d_in,
            "arch": arch, "pool": args.pool, "pool_topk": v27.POOL_K[args.pool],
            "composition": bool(args.composition), "use_player": use_player,
            "use_freq": False,
            "phase": phase, "seeds": per_seed, "norms": norms,
            "ensemble_top1": float(e1.mean()), "ensemble_top3": float(e3.mean()),
            "v9_dirs": ["runs/bc_seq_v9a42", "runs/bc_seq_v9a43"],
            "v12_dirs": ["runs/bc_seq_v12a42", "runs/bc_seq_v12a43"],
            "v12_ppo": "runs/agent_kpl_v12_patch/policy_ppo.pt",
        }, out)
        pa = entry["paired_top3_vs_ref"]
        print(f"[save] {out}\n       ref v25 {r3.mean():.4f} -> {arch} {e3.mean():.4f} "
              f"({pa['delta']*100:+.2f}pp CI[{pa['ci95'][0]*100:+.2f},{pa['ci95'][1]*100:+.2f}])",
              flush=True)

    if "ban" in report["phases"] and "pick" in report["phases"]:
        ban = report["phases"]["ban"]
        pick = report["phases"]["pick"]
        overall_ref = (ban["ref_v25"]["top3"] + pick["ref_v25"]["top3"]) / 2
        overall_new = (ban["ens_top3"] + pick["ens_top3"]) / 2
        report["overall"] = {
            "ref_top3": overall_ref, "new_top3": overall_new,
            "delta": overall_new - overall_ref,
            "ref_top1": (ban["ref_v25"]["top1"] + pick["ref_v25"]["top1"]) / 2,
            "new_top1": (ban["ens_top1"] + pick["ens_top1"]) / 2,
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {args.report}")
    if "overall" in report:
        print(f"== overall Top-3: ref v25 {report['overall']['ref_top3']:.4f} -> "
              f"v29 {report['overall']['new_top3']:.4f} "
              f"({report['overall']['delta'] * 100:+.2f}pp)")
        print(f"== overall Top-1: {report['overall']['ref_top1']:.4f} -> "
              f"{report['overall']['new_top1']:.4f}")


if __name__ == "__main__":
    main()
