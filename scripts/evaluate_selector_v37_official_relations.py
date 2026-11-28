"""v37: official (design-intent) hero relations as a second relation source.

`data/kb/hero_relations_official.csv` is scraped from pvp.qq.com hero pages: for
every hero, two "counters", two "countered_by" and two "partner" edges, each with
the official reason text.  That is a *different* signal from our camp table, which
is built from observed co-occurrence: official = design intent, camp = measured.

This script appends a relation prior built purely from the official edges and
tests whether it adds anything over the camp prior the models already use.

Arms
----
``official``  two new columns: official relation prior (pick) + ban prior
``both``      the average of the camp prior (already a feature column) and the
              official prior, replacing those two columns
``camp``      control: the frozen refits, no new columns

Usage
-----
    python scripts/evaluate_selector_v37_official_relations.py --arm official --seeds 42 43 44 45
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
REL_COL, BANREL_COL = 5, 6


def build_official_matrices(path: Path, table) -> tuple[np.ndarray, np.ndarray]:
    """counter[i][j] = i counters j; duo[i][j] = i partners j (table order)."""
    df = pd.read_csv(path)
    pos = {int(h): i for i, h in enumerate(table.hero_ids)}
    n = len(table.hero_ids)
    counter = np.zeros((n, n), dtype=np.float32)
    duo = np.zeros((n, n), dtype=np.float32)
    for _, r in df.iterrows():
        a, b = pos.get(int(r["hero_id"])), pos.get(int(r["other_id"]))
        if a is None or b is None:
            continue
        rel = str(r["relation"])
        if rel == "counters":
            counter[a, b] = 1.0
        elif rel == "countered_by":
            counter[b, a] = 1.0
        elif rel == "partner":
            duo[a, b] = 1.0
            duo[b, a] = 1.0
    return counter, duo


def official_prior(data: dict, counter: np.ndarray, duo: np.ndarray,
                   w_duo: float) -> np.ndarray:
    n = len(data["actions"])
    out = np.zeros((n, counter.shape[0]), dtype=np.float32)
    ph = data["prefix_heroes"].numpy()
    pk = data["prefix_kind"].numpy()
    ps = data["prefix_side"].numpy()
    sides = data["sides"].numpy()
    for i in range(n):
        own = ph[i][(pk[i] == 1) & (ps[i] == sides[i]) & (ph[i] >= 0)]
        opp = ph[i][(pk[i] == 1) & (ps[i] != sides[i]) & (ph[i] >= 0)]
        if len(opp):
            out[i] += counter[:, opp].mean(axis=1)
        if len(own):
            out[i] += w_duo * duo[:, own].mean(axis=1)
    return out


def z_with(train_stats, arr: np.ndarray) -> np.ndarray:
    return (arr - train_stats[0]) / train_stats[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", default="official", choices=["official", "both"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    ap.add_argument("--pool", default="wide", choices=["base", "wide", "full"])
    ap.add_argument("--relations", type=Path, default=Path("data/kb/hero_relations_official.csv"))
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--save-prefix", type=Path, default=None)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--ref-ban", type=Path, default=Path("runs/selector_v31raw_ens_ban.pt"))
    ap.add_argument("--ref-pick", type=Path, default=Path("runs/selector_v29np_ens_pick.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--out", type=Path, default=Path("reports/selector_v37_official.json"))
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
    caps, _ = load_caps(args.caps)
    counter, duo = build_official_matrices(args.relations, table)
    print(f"[official] counter edges={int((counter > 0).sum())} duo={int((duo > 0).sum())}",
          flush=True)

    # train-split statistics for the z-score (leakage-free)
    raw = {k: official_prior(data[k], counter, duo, 0.5) for k in data}
    raws = {k: official_prior(data[k], counter, duo, 1.0) for k in data}
    rel_stats = (float(np.concatenate([raw[k].reshape(-1) for k in data]).mean()),
                 float(np.concatenate([raw[k].reshape(-1) for k in data]).std() + 1e-6))
    ban_stats = (float(np.concatenate([raws[k].reshape(-1) for k in data]).mean()),
                 float(np.concatenate([raws[k].reshape(-1) for k in data]).std() + 1e-6))
    print(f"[official] rel z-stats={rel_stats} banrel z-stats={ban_stats}", flush=True)

    report = {"arm": args.arm, "pool": args.pool, "seeds": args.seeds, "phases": {}}
    for phase, ps in PHASES.items():
        rows = {k: [r for r in rows_all[args.pool][k] if r["ph"] in ps]
                for k in ("train", "val", "test")}
        rows = {k: append_composition(v, data[k], table) for k, v in rows.items()}
        if phase == "pick":
            rows = {k: v27.drop_player(v, 6) for k, v in rows.items()}
        if phase == "ban":
            rows = {k: append_capabilities(v, data[k], table, caps, "raw") for k, v in rows.items()}
        # reference must be scored on its own feature layout, before the new columns
        ref_sc = score_frozen(args.ref_ban if phase == "ban" else args.ref_pick, rows["test"])
        r1, r3 = v27.rank_metrics(rows["test"], ref_sc)

        # append the official prior (and optionally blend it with the camp column)
        for split in rows:
            z = z_with(rel_stats, raw[split])
            zb = z_with(ban_stats, raws[split])
            for r in rows[split]:
                i = r["di"]
                col = torch.tensor([[z[i, c] for c in r["cand"]]], dtype=torch.float32).T
                colb = torch.tensor([[zb[i, c] for c in r["cand"]]], dtype=torch.float32).T
                if args.arm == "both":
                    col = (r["x"][:, REL_COL:REL_COL + 1] + col) / 2.0
                    colb = (r["x"][:, BANREL_COL:BANREL_COL + 1] + colb) / 2.0
                r["x"] = torch.cat([r["x"], col, colb], dim=1)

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
        entry = {"arch": arch, "input_dim": d_in, "ref_top3": float(r3.mean()),
                 "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()),
                 "paired_vs_ref": v27.paired_delta(r3, e3), "per_seed": per_seed}
        report["phases"][phase] = entry
        print(f"  [{phase}] ENS {e3.mean():.4f} | ref {r3.mean():.4f} "
              f"({entry['paired_vs_ref']['delta']*100:+.2f}pp "
              f"CI[{entry['paired_vs_ref']['ci95'][0]*100:+.2f},"
              f"{entry['paired_vs_ref']['ci95'][1]*100:+.2f}])", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {args.out}")


if __name__ == "__main__":
    main()
