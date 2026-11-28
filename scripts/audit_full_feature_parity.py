"""Full feature-matrix parity: serve ``_rerank`` rows vs offline candidate rows.

Matches decisions by (match, game, step), then reports per-column mean |diff| so
the remaining serve/offline gap can be attributed to specific feature blocks.
"""

from __future__ import annotations
import os

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402
from evaluate_selector_v28 import append_composition  # noqa: E402
from evaluate_selector_v31_capabilities import append_capabilities, load_caps  # noqa: E402

COLUMNS = (["za", "zb", "inv_rank_a", "inv_rank_b", "meta", "rel", "banrel",
            "camp_ban", "camp_pick"]
           + [f"role_{i}" for i in range(5)]
           + ["meta_pick", "meta_ban", "ph0", "ph1", "ph2", "ph3", "side0", "side1", "pick"]
           + [f"player{i}" for i in range(20)]
           + [f"comp{i}" for i in range(6)]
           + [f"cap{i}" for i in range(8)])


def main() -> None:
    args = type("A", (), {
        "meta": Path("runs/agent_kpl_v12_patch/hero_meta.npz"),
        "patch_descriptors": Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"),
        "ranked_meta": Path("data/processed/camp_ranked_meta.npz"),
        "raw_games": Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl",
        "train_start": "2026-08-01", "train_end": "2026-09-01",
        "val_start": "2026-09-01", "val_end": "2026-10-01",
        "test_start": "2026-10-01", "test_end": "2026-11-01",
    })()
    data, table = v27.load_splits(args)
    test = data["test"]
    rows_all = torch.load("runs/selector_v27_rows.pt", map_location="cpu", weights_only=False)["rows"]
    caps, _ = load_caps(Path("data/kb/hero_capabilities_133.csv"))

    # decision index -> (match, game, step within game)
    key_of = {}
    last_game, step = None, 0
    for i in range(len(test["series_ids"])):
        g = (str(test["series_ids"][i]), int(test["game_nos"][i]))
        step = 0 if g != last_game else step + 1
        last_game = g
        key_of[i] = (g[0], g[1], step)

    offline = {}
    for phase, ps in (("ban", (0, 2)), ("pick", (1, 3))):
        rows = [r for r in rows_all["wide"]["test"] if r["ph"] in ps]
        rows = append_composition(rows, test, table)
        if phase == "ban":
            rows = append_capabilities(rows, test, table, caps, "raw")
        else:
            rows = v27.drop_player(rows, 6)
        for r in rows:
            offline[(key_of[r["di"]][0], key_of[r["di"]][1], key_of[r["di"]][2], phase)] = r

    diffs = {}
    matched = unmatched = 0
    with open("runs/serve_features.jsonl", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            k = (rec["match"], rec["game"], rec["step"], rec["phase"])
            r = offline.get(k)
            if r is None:
                unmatched += 1
                continue
            if [int(c) for c in r["cand"]] != rec["cand"]:
                unmatched += 1
                continue
            off = r["x"].numpy()
            srv = np.asarray(rec["feats"], dtype=np.float64)
            if off.shape != srv.shape:
                unmatched += 1
                continue
            matched += 1
            d = np.abs(off - srv).mean(axis=0)
            for j, v in enumerate(d):
                diffs.setdefault(j, []).append(float(v))

    print(f"matched {matched} decisions, unmatched {unmatched}")
    if not diffs:
        return
    rows = sorted(diffs.items(), key=lambda kv: -np.mean(kv[1]))
    print(f"\n{'col':16s} {'mean|d|':>10s} {'max':>10s}  n")
    for j, vals in rows[:15]:
        name = COLUMNS[j] if j < len(COLUMNS) else f"extra{j}"
        print(f"{name:16s} {np.mean(vals):10.6f} {np.max(vals):10.6f}  {len(vals)}")
    total = float(np.mean([np.mean(v) for v in diffs.values()]))
    print(f"\noverall mean |diff| across columns: {total:.6f}")


if __name__ == "__main__":
    main()
