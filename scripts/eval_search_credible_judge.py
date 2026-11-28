"""Credible-judge search: redo the MCTS/rollout rerank experiment with a
validated lineup->win judge.

Controlled design (mirrors ``scripts/eval_mcts_rerank.py`` / experiment R):
  * identical states, identical base policy, identical candidate sets;
  * three arms differ ONLY in the judge used to rerank candidates:
      base     - no rerank (selector order)
      value    - old draft-value margin (R's judge)
      win      - calibrated 赛事 lineup->win model (AUC 0.80 on 2026-10)

Clean holdout: states come from 2026-10 games.  The win model was trained on
< 2026-10-01 games, the v6 base policy on < 2026-07-01 games.

Usage:
    python -I scripts/eval_search_credible_judge.py --max-states 600
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def roc_auc_score(y, s):
    """Tie-aware Mann-Whitney AUC without importing sklearn after torch."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    pos, neg = s[y == 1.0], s[y == 0.0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    neg_s = np.sort(neg)
    lo = np.searchsorted(neg_s, pos, side="left")
    hi = np.searchsorted(neg_s, pos, side="right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(neg)))

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from kplbp.env.draft import DraftState, HeroTable, apply_meta_override  # noqa: E402
from kplbp.env.value import HeroValueModel  # noqa: E402
from kplbp.paths import (  # noqa: E402
    GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET, MODELS_DIR, REPORTS_DIR,
)
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import SeqBlendRuntime  # noqa: E402
from bp_decision_aid import LineupAid  # noqa: E402


def sample_states(games: pd.DataFrame, table: HeroTable, max_states: int,
                  seed: int, rate: float = 0.18):
    """Sample pre-action decision states with their game date and outcome.

    Copied from eval_mcts_rerank.iter_states and extended with (date, blue_win).
    """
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
            bans = {"blue": [int(x) for x in row.bans_blue],
                    "red": [int(x) for x in row.bans_red]}
            picks = {"blue": [int(x) for x in row.picks_blue],
                     "red": [int(x) for x in row.picks_red]}
            idx = {"bans_blue": 0, "bans_red": 0,
                   "picks_blue": 0, "picks_red": 0}
            ok = True
            date_str = str(row.date)[:10]
            blue_win = float(row.blue_win)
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
                if len(out) < max_states and rng.random() < rate:
                    out.append((state.clone(), int(pos), side, kind,
                                date_str, blue_win, str(row.match_id)))
                state.apply(pos)
            if not ok:
                break
            used.setdefault(blue_team, set()).update(int(x) for x in row.picks_blue)
            used.setdefault(red_team, set()).update(int(x) for x in row.picks_red)
            if len(out) >= max_states:
                return out
    return out


def score_candidates(state, runtime, aid, value_model, side, candidates):
    """Roll out each candidate and score the resulting lineup with both judges."""
    vm_scores, wr_scores, win_flags = {}, {}, {}
    for cand in candidates:
        hid = int(cand["hero_id"])
        clone = state.clone()
        clone.apply_hero_id(hid)
        steps = 0
        while not clone.done and steps < 30:
            pos = runtime.act(clone, deterministic=True)
            clone.apply(int(pos))
            steps += 1
        if not clone.done:
            vm_scores[hid] = -1e9
            wr_scores[hid] = -1e9
            win_flags[hid] = False
            continue
        blue, red = clone.final_lineups()
        vm = value_model.value_margin(blue, red)
        vm_scores[hid] = float(vm if side == "blue" else -vm)
        my, opp = (blue, red) if side == "blue" else (red, blue)
        wr_scores[hid] = float(aid.win_rate(my, opp))
        win_flags[hid] = True
    return vm_scores, wr_scores, win_flags


def ranks_of(actual_id, cand_ids, scores):
    order = sorted(cand_ids, key=lambda h: scores.get(h, -1e9), reverse=True)
    return order.index(actual_id) + 1, order[0]


def cluster_bootstrap_auc(y, s, groups, n_boot=400, seed=0):
    """AUC with a match-level cluster bootstrap for a CI."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    groups = np.asarray(groups)
    if len(np.unique(y)) < 2:
        return float("nan"), (float("nan"), float("nan"))
    point = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    boots = []
    for _ in range(n_boot):
        take = rng.choice(ug, size=len(ug), replace=True)
        ii = np.concatenate([idx_by_g[g] for g in take])
        if len(np.unique(y[ii])) < 2:
            continue
        boots.append(roc_auc_score(y[ii], s[ii]))
    if not boots:
        return point, (float("nan"), float("nan"))
    return point, (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2026-10-01")
    ap.add_argument("--end", default="2026-11-01")
    ap.add_argument("--max-states", type=int, default=600)
    ap.add_argument("--candidates", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-pr", type=float, default=0.0,
                    help="LineupAid min_pick_rate; 0 matches the calibrated model")
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--out", type=Path,
                    default=REPORTS_DIR / "search_credible_judge.json")
    args = ap.parse_args()

    torch.set_num_threads(1)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5)
                  & (games["date"] >= args.start)
                  & (games["date"] < args.end)].copy()
    print(f"[data] holdout games={games.shape[0]} match_ids={games.match_id.nunique()}", flush=True)

    heroes = pd.read_parquet(HEROES_PARQUET)
    spec_ids = [int(h) for h in json.loads(
        (MODELS_DIR / "feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]]
    table = HeroTable.from_frame(heroes, spec_ids)
    apply_meta_override(table, ROOT / "runs/agent_kpl_v6_rank/hero_meta.npz")
    value_model = HeroValueModel.from_frame(heroes, spec_ids)

    ppo = DraftPolicy.load(ROOT / "runs/agent_kpl_v6_rank/policy_ppo.pt")
    seq = SeqDraftPolicy.load(ROOT / "runs/agent_kpl_v6_rank/policy_seq.pt")
    runtime = SeqBlendRuntime(ppo=ppo, seq=seq, table=table,
                              seq_weights=(0.9, 0.9, 1.0, 0.6), temperature=0.85)
    aid = LineupAid(MODELS_DIR / "lineup_win_model.json",
                    ROOT / "data/processed/91m/hero_daily.parquet",
                    strict=True, min_pick_rate=args.min_pr)

    states = sample_states(games, table, args.max_states, args.seed)
    print(f"[data] sampled decision states={len(states)}", flush=True)
    rows = []
    for i, (state, actual_pos, side, kind, date_str, blue_win, match_id) in enumerate(states):
        aid.set_date(date_str)
        top = runtime.topk(state, k=args.candidates)
        actual_id = int(table.hero_ids[actual_pos])
        cand_ids = [int(x["hero_id"]) for x in top]
        in_cand = actual_id in cand_ids
        vm, wr, ok = score_candidates(state, runtime, aid, value_model,
                                      side, top)
        if not all(ok.values()):
            continue
        vm_order = sorted(cand_ids, key=lambda h: vm[h], reverse=True)
        wr_order = sorted(cand_ids, key=lambda h: wr[h], reverse=True)
        vm_choice, wr_choice = vm_order[0], wr_order[0]
        base_rank = cand_ids.index(actual_id) + 1 if in_cand else -1
        vm_rank = vm_order.index(actual_id) + 1 if in_cand else -1
        wr_rank = wr_order.index(actual_id) + 1 if in_cand else -1
        actual_win = 1.0 if ((side == "blue" and blue_win == 1.0)
                             or (side == "red" and blue_win == 0.0)) else 0.0
        rows.append({
            "match_id": match_id, "date": date_str, "kind": kind, "side": side,
            "actual": actual_id, "in_cand": in_cand,
            "base_rank": base_rank, "vm_rank": vm_rank, "wr_rank": wr_rank,
            "base_choice": cand_ids[0], "vm_choice": vm_choice, "wr_choice": wr_choice,
            "base_wr": wr[cand_ids[0]], "vm_wr": wr[vm_choice], "wr_wr": wr[wr_choice],
            "actual_wr": wr.get(actual_id),
            "base_vm": vm[cand_ids[0]], "actual_vm": vm.get(actual_id),
            "actual_win": actual_win, "blue_win": blue_win,
            "cand_ids": cand_ids,
            "base_probs": [float(x["prob"]) for x in top],
            "wr_scores": [wr[h] for h in cand_ids],
            "vm_scores": [vm[h] for h in cand_ids],
        })
        if (i + 1) % 100 == 0:
            print(f"[run] {i + 1}/{len(states)}", flush=True)

    df = pd.DataFrame(rows)
    cov = df[df.in_cand].copy()
    n = int(cov.shape[0])

    def acc(rank_col):
        return {"top1": float((cov[rank_col] == 1).mean()) if n else float("nan"),
                "top3": float((cov[rank_col] <= 3).mean()) if n else float("nan")}

    judge_validity = {}
    for name, score_col in (("win", "actual_wr"), ("value", "actual_vm")):
        if n and cov[score_col].notna().any():
            sub = cov[cov[score_col].notna()]
            auc, ci = cluster_bootstrap_auc(sub["actual_win"], sub[score_col],
                                            sub["match_id"], args.n_boot, args.seed)
            judge_validity[name] = {"auc": auc, "ci95": list(ci), "n": int(len(sub))}

    # Per-game aggregate: does the judge's per-state margin predict who won?
    gm = df.groupby("match_id").agg(
        blue_win=("blue_win", "first"),
        d_wr_actual=("actual_wr", "mean"),
        d_wr_chosen=("wr_wr", "mean"),
        d_wr_base=("base_wr", "mean"),
    )
    gm["judge_margin"] = gm.d_wr_actual - gm.d_wr_base
    gm["choice_margin"] = gm.d_wr_chosen - gm.d_wr_base
    game_auc, game_ci = cluster_bootstrap_auc(
        gm.blue_win.values, gm.judge_margin.fillna(0.0).values,
        gm.index.values, args.n_boot, args.seed)

    result = {
        "config": {k: (str(v) if isinstance(v, Path) else v)
                   for k, v in vars(args).items()} | {"n_states_total": len(states)},
        "summary": {
            "states_scored": int(len(df)),
            "candidate_coverage": float(df.in_cand.mean()) if len(df) else float("nan"),
            "expert_alignment": {
                "base": acc("base_rank"), "value_rerank": acc("vm_rank"),
                "win_rerank": acc("wr_rank"),
            },
            "mean_chosen_judge_score": {
                "base": float(df.base_wr.mean()),
                "value_rerank": float(df.vm_wr.mean()),
                "win_rerank": float(df.wr_wr.mean()),
            },
            "mean_chosen_value_margin": {
                "base": float(df.base_vm.mean()),
            },
            "disagreement_base_vs_win": float((df.base_choice != df.wr_choice).mean()),
            "disagreement_base_vs_value": float((df.base_choice != df.vm_choice).mean()),
        },
        "judge_validity": judge_validity,
        "game_level": {
            "n_games": int(len(gm)),
            "judge_margin_auc": game_auc,
            "judge_margin_ci95": list(game_ci),
            "mean_choice_margin": float(gm.choice_margin.mean()),
        },
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in
                      ("config", "summary", "judge_validity", "game_level")},
                     ensure_ascii=False, indent=2))
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
