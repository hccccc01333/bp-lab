"""Parity audit: offline vs serve feature columns for the v35 pick head.

Builds the same decisions twice -- once with the offline builder
(``evaluate_selector_v35_teamstyle.append_team_style``) and once through
``SelectorAssist._team_style_vec`` -- and reports per-column differences.
"""

from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402
import evaluate_selector_v35_teamstyle as v35  # noqa: E402
from evaluate_selector_v28 import append_composition  # noqa: E402
from kplbp.env.draft import DraftState  # noqa: E402
from kplbp.rl.selector_runtime import SelectorAssist, load_capability_table  # noqa: E402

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
rows_all = torch.load("runs/selector_v27_rows.pt", map_location="cpu", weights_only=False)["rows"]
caps, _ = v35.load_caps(Path("data/kb/hero_capabilities_133.csv"))
games = pd.read_parquet("data/processed/games.parquet")
hist, rate = v35.build_history(games)

test = data["test"]
rows = [r for r in rows_all["wide"]["test"] if r["ph"] in (1, 3)][:40]
rows = append_composition(rows, test, table)
rows = v27.drop_player(rows, 6)
off = v35.append_team_style(rows, test, table, caps, hist, rate)

rt_caps = load_capability_table(Path("data/kb/hero_capabilities_133.csv"))
hero_id_of = {i: int(h) for i, h in enumerate(table.hero_ids)}
side_lookup = {}
for _, r in games.iterrows():
    side_lookup[(str(r["match_id"]), int(r["game_no"]))] = (
        int(r["blue_team_id"]), int(r["red_team_id"]))

diffs = []
for i, r in enumerate(off[:20]):
    o = r["x"][:, -5:].numpy()
    di = r["di"]
    key = (str(test["series_ids"][di]), int(test["game_nos"][di]))
    teams = side_lookup.get(key)
    if teams is None:
        continue
    side_idx = int(test["sides"][di])
    side = "blue" if side_idx == 0 else "red"
    date_str = str(pd.Timestamp(test["dates"][di]))[:10]

    # rebuild the same draft state from the prefix, then call the runtime helper
    d = DraftState(hero_table=table, rules_ban_count=5, fearless=True)
    n = int(test["seq_len"][di])
    heroes = test["prefix_heroes"][di, :n].tolist()
    kinds = test["prefix_kind"][di, :n].tolist()
    sides = test["prefix_side"][di, :n].tolist()
    for h, k, s in zip(heroes, kinds, sides):
        if int(k) == 1:
            d.picks("blue" if int(s) == 0 else "red").append(hero_id_of[int(h)])
        else:
            d.bans("blue" if int(s) == 0 else "red").append(hero_id_of[int(h)])

    assist = SelectorAssist(
        base=None, v9=[], table=table, selectors={}, norms={},
        team_style=True, caps=rt_caps, style_hist=hist, style_global=rate,
    )
    assist.set_team_context(teams[0], teams[1], date_str)
    rt = np.asarray(assist._team_style_vec(side, r["cand"]), dtype=float)
    diffs.append(np.abs(o - rt).mean(axis=0))
    if i < 3:
        print("offline:", np.round(o[0], 5))
        print("runtime:", np.round(rt[0], 5))

if diffs:
    d = np.asarray(diffs)
    print(f"\nn compared rows: {len(d)}")
    for j, name in enumerate(["own_pref", "opp_pref", "diff", "own_style_cos", "opp_style_cos"]):
        print(f"  {name:14s} mean|diff|={d[:, j].mean():.6f}  max={d[:, j].max():.6f}")
