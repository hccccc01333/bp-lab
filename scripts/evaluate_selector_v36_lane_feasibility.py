"""v36: lane-feasibility filtering of the pick candidate pool.

The environment masks by hero id and cross-game pools, but it never checks that a
team can still field five *distinct lanes*.  A five-mid draft is legal in our
env.  The hero knowledge base carries multi-lane assignments (T/J/M/A/S), so we
can filter candidates that make the team's pick set unmatchable.

This is a pool-level intervention: the frozen pick head is scored on the same
rows, once with the full candidate set and once with only feasible candidates.

Usage
-----
    python scripts/evaluate_selector_v36_lane_feasibility.py
"""

from __future__ import annotations
import os

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_selector_v27 as v27  # noqa: E402
from evaluate_selector_v28 import append_composition  # noqa: E402
from evaluate_selector_v33_exchange import score_frozen  # noqa: E402

LANES = ("T", "J", "M", "A", "S")


def load_lanes(path: Path) -> dict[int, set[str]]:
    df = pd.read_csv(path)
    out = {}
    for _, r in df.iterrows():
        hid = int(r["hero_id"])
        if hid < 0:
            continue
        lanes = {x for x in str(r["lanes"]).split("|") if x}
        if lanes:
            out[hid] = lanes
    return out


def matchable(hero_lane_sets: list[set[str]]) -> bool:
    """Can these heroes be assigned distinct lanes (bipartite matching)?"""
    if not hero_lane_sets:
        return True
    assign: dict[str, int] = {}

    def augment(i: int, seen: set[str]) -> bool:
        for lane in hero_lane_sets[i]:
            if lane in seen:
                continue
            seen.add(lane)
            if lane not in assign or augment(assign[lane], seen):
                assign[lane] = i
                return True
        return False

    for i in range(len(hero_lane_sets)):
        if not augment(i, set()):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", default="wide", choices=["base", "wide", "full"])
    ap.add_argument("--lanes", type=Path, default=Path("data/kb/hero_lanes_143.csv"))
    ap.add_argument("--ref-pick", type=Path, default=Path("runs/selector_v29np_ens_pick.pt"))
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--out", type=Path, default=Path("reports/selector_v36_lane.json"))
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
    lanes = load_lanes(args.lanes)
    hero_id_of = {i: int(h) for i, h in enumerate(table.hero_ids)}

    def own_picks(data_split, i):
        n = int(data_split["seq_len"][i])
        heroes = data_split["prefix_heroes"][i, :n].tolist()
        kinds = data_split["prefix_kind"][i, :n].tolist()
        sides = data_split["prefix_side"][i, :n].tolist()
        own = int(data_split["sides"][i])
        return [hero_id_of[int(h)] for h, k, s in zip(heroes, kinds, sides)
                if int(k) == 1 and int(s) == own]

    result = {}
    for split_name in ("val", "test"):
        rows = [r for r in rows_all[args.pool][split_name] if r["ph"] in (1, 3)]
        rows = append_composition(rows, data[split_name], table)
        rows = v27.drop_player(rows, 6)
        scores = score_frozen(args.ref_pick, rows)
        h1, h3 = v27.rank_metrics(rows, scores)

        kept_rows, kept_scores = [], []
        dropped = 0
        expert_dropped = 0
        for r, s in zip(rows, scores):
            base = own_picks(data[split_name], r["di"])
            base_lanes = [lanes.get(h, set()) for h in base]
            keep_idx = []
            for j, c in enumerate(r["cand"]):
                hid = hero_id_of[int(c)]
                trial = base_lanes + [lanes.get(hid, set())]
                if any(not s_ for s_ in trial):
                    keep_idx.append(j)     # unknown lanes: keep (do not guess)
                    continue
                if matchable(trial):
                    keep_idx.append(j)
            if not keep_idx:
                dropped += 1
                continue
            if r["label"] >= 0 and r["label"] not in keep_idx:
                expert_dropped += 1
            nr = dict(r)
            nr["cand"] = [r["cand"][j] for j in keep_idx]
            nr["label"] = keep_idx.index(r["label"]) if r["label"] in keep_idx else -1
            kept_rows.append(nr)
            kept_scores.append(np.asarray([s[j] for j in keep_idx]))
            dropped += len(r["cand"]) - len(keep_idx)
        f1, f3 = v27.rank_metrics(kept_rows, kept_scores)
        cov = float(np.mean([r["label"] >= 0 for r in kept_rows])) if kept_rows else 0.0

        # paired comparison on the rows that survive filtering
        full_h3, filt_h3 = [], []
        kept_set = {(r["di"], r["ph"]) for r in kept_rows}
        for r, s, k, ks in zip(rows, scores, kept_rows, kept_scores):
            if (r["di"], r["ph"]) not in kept_set:
                continue
            order = np.argsort(-s)
            full_h3.append(int(r["expert"] in [r["cand"][int(j)] for j in order[:3]]))
            order_f = np.argsort(-ks)
            filt_h3.append(int(k["expert"] in [k["cand"][int(j)] for j in order_f[:3]]))

        result[split_name] = {
            "n": len(rows),
            "top1_full": float(h1.mean()), "top3_full": float(h3.mean()),
            "top1_filtered": float(f1.mean()), "top3_filtered": float(f3.mean()),
            "paired_top3_full_vs_filtered": v27.paired_delta(
                np.asarray(full_h3), np.asarray(filt_h3)),
            "candidates_removed": int(dropped),
            "rows_dropped": int(len(rows) - len(kept_rows)),
            "expert_infeasible": int(expert_dropped),
            "coverage_after": cov,
        }
        print(f"[{split_name}] n={len(rows)} full top3={h3.mean():.4f} "
              f"filtered top3={f3.mean():.4f} (removed {dropped} candidates, "
              f"{len(rows) - len(kept_rows)} rows, expert infeasible {expert_dropped})", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    import json
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {args.out}")


if __name__ == "__main__":
    main()
