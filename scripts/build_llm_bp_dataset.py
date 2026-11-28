"""Build the LLM fine-tuning dataset for constrained-candidate BP decisions.

Design (v41 LLM route, user-approved 2026-11-19):
  * candidate pool = LOTO wide pool (v9/v12 top-15 union), read from
    ``runs/selector_loto_rows.pt`` so it is IDENTICAL to the deployed selector's pool;
  * answer = a single letter A..Q pointing at the correct candidate (constrained
    decoding masks the logits to these letters at inference);
  * prompt = a Chinese text rendering of the draft state (phase, both sides'
    banned/picked heroes, series context) + the numbered candidate list.

The state is reconstructed from the SAME ``seq.extract`` pipeline that produced
the selector rows.  Each selector row carries ``di`` = index into data["actions"],
so we can recover the exact prefix (prefix_heroes / prefix_kind / prefix_side) for
that decision and render it as text.  No new data source is introduced.

Output: ``data/processed/llm_bp_dataset.jsonl`` with one record per decision:
    {"id": <di>, "tournament": <league_id>, "phase": <int>,
     "prompt": <str>, "answer": <letter>, "answer_idx": <int>,
     "cand": [hero_id, ...], "expert": <hero_id>}

Usage (from the .venv_llm environment):
    .venv_llm/Scripts/python.exe scripts/build_llm_bp_dataset.py
"""

from __future__ import annotations

import argparse
import json
import string
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.paths import (  # noqa: E402
    GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET,
    PROCESSED_DIR, RUNS_DIR, REPORTS_DIR,
)
import train_bc_seq as seq  # noqa: E402
from evaluate_oct_holdout import build_table  # noqa: E402

ROWS = RUNS_DIR / "selector_loto_rows.pt"
OUT = PROCESSED_DIR / "llm_bp_dataset.jsonl"
STATS = REPORTS_DIR / "llm_bp_dataset_stats.json"

LOTO_START = "2025-01-01"
LOTO_END = "2026-11-01"
PHASE_NAMES = {0: "首轮Ban", 1: "首轮Pick", 2: "二轮Ban", 3: "二轮Pick"}
MAX_CAND_LETTERS = 17  # A..Q, wide pool tops out around 17
LOTO_TOURNAMENTS = {
    "20250001", "20250002", "20250003", "20250004",
    "20260001", "20260002", "20260003", "20260004",
}


def load_hero_names(heroes: pd.DataFrame, table) -> tuple[dict[int, str], dict[int, str]]:
    """Map both raw hero_id and table index -> Chinese name."""
    raw = dict(zip(heroes["hero_id"].astype(int), heroes["hero_name"].astype(str)))
    by_idx = {i: raw.get(int(h), str(h)) for i, h in enumerate(table.hero_ids)}
    return raw, by_idx


def render_state(ph: int, prefix_h, prefix_k, prefix_s, seq_len: int,
                 table, name_by_idx: dict[int, str]) -> str:
    """Render the prefix actions into a readable Chinese state description."""
    blue_bans, red_bans = [], []
    blue_picks, red_picks = [], []
    for j in range(min(int(seq_len), len(prefix_h))):
        hpos = int(prefix_h[j])
        if hpos < 0:
            continue
        name = name_by_idx.get(hpos, f"英雄{hpos}")
        kind = int(prefix_k[j])  # 0=ban, 1=pick
        side = int(prefix_s[j])  # 0=blue, 1=red
        if kind == 0:
            (blue_bans if side == 0 else red_bans).append(name)
        else:
            (blue_picks if side == 0 else red_picks).append(name)

    def fmt(xs):
        return "、".join(xs) if xs else "无"

    return (
        f"阶段：{PHASE_NAMES.get(ph, str(ph))}。\n"
        f"蓝方已Ban：{fmt(blue_bans)}；蓝方已Pick：{fmt(blue_picks)}。\n"
        f"红方已Ban：{fmt(red_bans)}；红方已Pick：{fmt(red_picks)}。"
    )


# 44-dim selector feature layout (from evaluate_selector_v25.build_rows_v25,
# wide pool: use_priors=True, use_freq=False, use_player=True):
#   [0] za=v12 z-score, [1] zb=v9 z-score, [2] 1/rank_a, [3] 1/rank_b
#   [4] meta prior, [5] relation prior, [6] ban-relation prior,
#   [7] camp_ban prior, [8] camp_pick prior
#   [9:15] role one-hot, [15] meta_pick rate, [16] meta_ban rate
#   [17:21] phase one-hot, [21:23] side one-hot, [23] pick flag
#   [24:44] player features (20 dims) -- NOT textualized (see prereg).
#
# Only the 3 strongest prior signals are textualized, in a COMPACT numeric
# format to keep prompts <768 tokens (see v2 prereg):
#   模型分 (v12/v9 z-score, the selector's dominant signal),
#   出场率 (global meta_pick), 关系 (relation prior).
def format_features(vec) -> str:
    v = [float(x) for x in vec]
    return f" [分{v[0]:.2f}/{v[1]:.2f} 出{v[15]:.2f} 关{v[5]:+.2f}]"


def build_prompt(state_text: str, cand_ids: list[int], raw_names: dict[int, str],
                 feat_texts: list[str] | None = None) -> str:
    lines = [state_text, "请选择下一个Ban/Pick英雄。合法候选："]
    letters = string.ascii_uppercase[: min(len(cand_ids), MAX_CAND_LETTERS)]
    for j, (letter, hid) in enumerate(zip(letters, cand_ids)):
        name = raw_names.get(int(hid), str(hid))
        extra = feat_texts[j] if feat_texts else ""
        lines.append(f"{letter}. {name}{extra}")
    lines.append("只输出一个字母。")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta", default="runs/agent_kpl_v12_patch/hero_meta.npz")
    ap.add_argument("--patch-descriptors", default="data/processed/patch_descriptors.npz")
    ap.add_argument("--raw-games", default=None)
    ap.add_argument("--with-features", action="store_true",
                    help="v2: append the 11 core numeric priors of each candidate to the prompt")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    torch.set_num_threads(1)

    # 1) rebuild the exact data used by the selector cache
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    games = games.sort_values(["match_id", "game_no"])
    pool = games[(games["date"] >= LOTO_START) & (games["date"] < LOTO_END)].copy()

    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = build_table(games, "2026-10-01", 42, heroes, hero_ids, Path(args.meta))

    raw_names, name_by_idx = load_hero_names(heroes, table)

    lineups_map = player_vocab = player_pool = form_map = None
    if args.raw_games and Path(args.raw_games).exists():
        lineups_map, player_vocab, player_pool, form_map = seq.build_player_context(
            Path(args.raw_games), table, "2026-07-01")
    patch_desc = seq.load_patch_descriptors(Path(args.patch_descriptors)) \
        if Path(args.patch_descriptors).exists() else None

    samples, issues = seq.extract(
        pool, table, 20, False, lineups_map, player_vocab, form_map)
    data = seq.to_data(samples, table, {}, player_pool, None, None, None, patch_desc)
    print(f"[data] decisions={len(data['actions'])} issues={issues}", flush=True)

    series_to_league = dict(zip(pool["match_id"].astype(str), pool["league_id"].astype(str)))
    league_of = np.asarray([series_to_league.get(str(s), "unknown")
                            for s in data["series_ids"]], dtype=object)

    # 2) load the exact selector rows (wide pool)
    blob = torch.load(ROWS, map_location="cpu", weights_only=False)
    rows = blob["rows"]["wide"]
    print(f"[rows] wide decisions={len(rows)}", flush=True)

    prefix_h = data["prefix_heroes"].numpy()
    prefix_k = data["prefix_kind"].numpy()
    prefix_s = data["prefix_side"].numpy()
    seq_len = data["seq_len"].numpy()

    letters = string.ascii_uppercase
    records = []
    stats = {"n": 0, "expert_in_cand": 0, "answer_letter_max": "", "tournaments": {}}
    max_letter_idx = -1
    n_skip_tournament = n_skip_expert = n_skip_letter = 0
    for r in rows:
        di = int(r["di"])
        t = str(league_of[di])
        if t not in LOTO_TOURNAMENTS:
            n_skip_tournament += 1
            continue
        # cand/expert are TABLE INDICES (0..n_heroes-1), not hero ids.
        cand_idx = [int(x) for x in r["cand"]]
        expert_idx = int(r["expert"])
        ph = int(r["ph"])
        if expert_idx not in cand_idx:
            n_skip_expert += 1
            continue  # expert action not in the wide pool -> not a valid decision
        ans_idx = cand_idx.index(expert_idx)
        if ans_idx >= MAX_CAND_LETTERS:
            n_skip_letter += 1
            continue
        max_letter_idx = max(max_letter_idx, ans_idx)

        # map table index -> hero_id for human-readable names
        cand_ids = [int(table.hero_ids[i]) for i in cand_idx]
        expert_id = int(table.hero_ids[expert_idx])

        state_text = render_state(ph, prefix_h[di], prefix_k[di], prefix_s[di],
                                  int(seq_len[di]), table, name_by_idx)
        feat_texts = None
        if args.with_features:
            # r["x"] is [n_cand, 44], aligned row-by-row with cand_idx.
            xrow = r["x"]
            feat_texts = [format_features(xrow[j]) for j in range(len(cand_idx))]
        prompt = build_prompt(state_text, cand_ids, raw_names, feat_texts)
        records.append({
            "id": di,
            "tournament": t,
            "phase": ph,
            "prompt": prompt,
            "answer": letters[ans_idx],
            "answer_idx": ans_idx,
            "cand": cand_ids,        # hero ids (for readability / audit)
            "cand_idx": cand_idx,    # table indices (for selector parity)
            "expert": expert_id,     # hero id
            "expert_idx": expert_idx,
        })
        stats["n"] += 1
        stats["expert_in_cand"] += 1
        stats["tournaments"][t] = stats["tournaments"].get(t, 0) + 1

    stats["answer_letter_max"] = letters[max_letter_idx] if max_letter_idx >= 0 else ""
    stats["skipped"] = {
        "non_loto_tournament": n_skip_tournament,
        "expert_not_in_pool": n_skip_expert,
        "beyond_letter_Q": n_skip_letter,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    stats_path = args.out.with_name(args.out.stem + "_stats.json") if args.out != OUT else STATS
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] wrote {len(records)} records -> {args.out}", flush=True)
    print(f"[stats] max answer letter={stats['answer_letter_max']} "
          f"tournaments={len(stats['tournaments'])}", flush=True)


if __name__ == "__main__":
    main()
