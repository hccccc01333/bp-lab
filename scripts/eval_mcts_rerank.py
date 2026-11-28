"""Rollout rerank (depth-1 MCTS) for the sequence agent, no training.

For a sample of 2026 H2 states:
  * base: v6 top-10 candidates;
  * each candidate is applied, the rest of the draft is completed with v6,
    and the final draft-value margin is used as the candidate score;
  * compare base Top-1/Top-3 with reranked Top-1/Top-3.

Usage:
    python scripts/eval_mcts_rerank.py --max-states 200 --candidates 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import DraftState, HeroTable, apply_meta_override  # noqa: E402
from kplbp.env.value import HeroValueModel  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET, REPORTS_DIR  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import SeqBlendRuntime  # noqa: E402


def iter_states(games: pd.DataFrame, table: HeroTable, max_states: int, seed: int):
    rng = np.random.default_rng(seed)
    out = []
    for _, series in games.groupby("match_id", sort=False):
        used: dict[str, set[int]] = {}
        for row in series.sort_values("game_no").itertuples(index=False):
            if len(row.bans_blue) < 5 or len(row.bans_red) < 5:
                break
            blue_team = str(row.blue_team_id)
            red_team = str(row.red_team_id)
            bs = getattr(row, "series_score_blue_before", 0)
            rs = getattr(row, "series_score_red_before", 0)
            state = DraftState(
                hero_table=table,
                rules_ban_count=5,
                fearless=True,
                sequence_template="kpl",
                bo=int(row.bo) if hasattr(row, "bo") else 7,
                game_index=int(row.game_no),
                series_score_blue=0 if pd.isna(bs) else int(bs),
                series_score_red=0 if pd.isna(rs) else int(rs),
                blue_used=set(used.get(blue_team, set())),
                red_used=set(used.get(red_team, set())),
            )
            bans = {"blue": [int(x) for x in row.bans_blue], "red": [int(x) for x in row.bans_red]}
            picks = {"blue": [int(x) for x in row.picks_blue], "red": [int(x) for x in row.picks_red]}
            idx = {"bans_blue": 0, "bans_red": 0, "picks_blue": 0, "picks_red": 0}
            ok = True
            for kind, side in state.sequence:
                key = ("bans_" if kind == "ban" else "picks_") + side
                arr = bans[side] if kind == "ban" else picks[side]
                if idx[key] >= len(arr):
                    ok = False
                    break
                hid = arr[idx[key]]
                idx[key] += 1
                pos = table.hero_ids.index(hid)
                if not state.is_legal(pos):
                    ok = False
                    break
                if len(out) < max_states and rng.random() < 0.18:
                    out.append((state.clone(), int(pos), side, kind))
                state.apply(pos)
            if not ok:
                break
            used.setdefault(blue_team, set()).update(int(x) for x in row.picks_blue)
            used.setdefault(red_team, set()).update(int(x) for x in row.picks_red)
            if len(out) >= max_states:
                return out
    return out


def mcts_score(state, runtime, value_model, actual_side, candidates):
    scores = {}
    for cand in candidates:
        clone = state.clone()
        clone.apply_hero_id(int(cand["hero_id"]))
        steps = 0
        while not clone.done and steps < 30:
            pos = runtime.act(clone, deterministic=True)
            clone.apply(int(pos))
            steps += 1
        if not clone.done:
            scores[int(cand["hero_id"])] = -1e9
            continue
        blue, red = clone.final_lineups()
        vm = value_model.value_margin(blue, red)
        scores[int(cand["hero_id"])] = float(vm if actual_side == "blue" else -vm)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo", type=Path, default=Path("runs/agent_kpl_v6_rank/policy_ppo.pt"))
    parser.add_argument("--seq", type=Path, default=Path("runs/agent_kpl_v6_rank/policy_seq.pt"))
    parser.add_argument("--hero-meta", type=Path, default=Path("runs/agent_kpl_v6_rank/hero_meta.npz"))
    parser.add_argument("--max-states", type=int, default=200)
    parser.add_argument("--candidates", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "mcts_rerank.json")
    args = parser.parse_args()

    torch.set_num_threads(1)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2026-07-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    heroes = pd.read_parquet(HEROES_PARQUET)
    spec_ids = [int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]]
    table = HeroTable.from_frame(heroes, spec_ids)
    apply_meta_override(table, args.hero_meta)
    value_model = HeroValueModel.from_frame(heroes, spec_ids)

    ppo = DraftPolicy.load(args.ppo)
    seq = SeqDraftPolicy.load(args.seq)
    runtime = SeqBlendRuntime(ppo, seq, table, (0.9, 0.9, 1.0, 0.6), 0.85)

    states = iter_states(games, table, args.max_states, args.seed)
    print(f"[mcts] sampled states={len(states)}", flush=True)
    base_hits = {"top1": 0, "top3": 0}
    rerank_hits = {"top1": 0, "top3": 0}
    candidate_hits = 0
    base_vm = []
    rerank_vm = []
    rows = []
    for i, (state, actual_pos, side, kind) in enumerate(states):
        top = runtime.topk(state, k=args.candidates)
        actual_id = int(table.hero_ids[actual_pos])
        cand_ids = [int(x["hero_id"]) for x in top]
        if actual_id not in cand_ids:
            rows.append({"actual": actual_id, "in_candidates": False})
            continue
        candidate_hits += 1
        base_rank = cand_ids.index(actual_id) + 1
        if base_rank <= 1:
            base_hits["top1"] += 1
        if base_rank <= 3:
            base_hits["top3"] += 1
        scores = mcts_score(state, runtime, value_model, side, top)
        ranked = sorted(cand_ids, key=lambda h: scores.get(h, -1e9), reverse=True)
        rerank_rank = ranked.index(actual_id) + 1
        if rerank_rank <= 1:
            rerank_hits["top1"] += 1
        if rerank_rank <= 3:
            rerank_hits["top3"] += 1
        base_vm.append(scores[cand_ids[0]])
        rerank_vm.append(scores[ranked[0]])
        rows.append({
            "actual": actual_id, "in_candidates": True, "side": side, "kind": kind,
            "base_rank": base_rank, "rerank_rank": rerank_rank,
            "base_choice": cand_ids[0], "rerank_choice": ranked[0],
            "base_vm": scores[cand_ids[0]], "rerank_vm": scores[ranked[0]],
        })
        if (i + 1) % 25 == 0:
            print(f"[mcts] {i + 1}/{len(states)}", flush=True)

    n = len(states)
    n_cand = max(1, candidate_hits)
    result = {
        "states": n,
        "candidate_coverage": candidate_hits / max(1, n),
        "base": {"top1": base_hits["top1"] / n_cand, "top3": base_hits["top3"] / n_cand,
                 "mean_value_margin": float(np.mean(base_vm)) if base_vm else None},
        "rerank": {"top1": rerank_hits["top1"] / n_cand, "top3": rerank_hits["top3"] / n_cand,
                   "mean_value_margin": float(np.mean(rerank_vm)) if rerank_vm else None},
        "candidates": args.candidates,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("states", "candidate_coverage", "base", "rerank")}, ensure_ascii=False, indent=2))
    print(f"[mcts] wrote {args.out}")


if __name__ == "__main__":
    main()
