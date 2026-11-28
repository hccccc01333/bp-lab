"""Decompose the credible-judge search failure: judge objective vs rollout fidelity.

Same 2026-10 decision states as eval_search_credible_judge.py.  For each
candidate we now score TWO rollouts:
  * v6 deterministic completion (as before)
  * random legal completion (seeded)
and also the judge score of the ACTUAL final lineup from the archive.

Three questions:
  Q1  How much discriminative power does the judge lose when fed a rollout
      lineup instead of the real final lineup?  (AUC true vs rollout)
  Q2  Does rollout judge score track the true lineup judge score?
  Q3  Does rerank damage to coach alignment depend on the rollout policy?
      If damage is similar for v6 and random, the bottleneck is objective
      mismatch; if it vanishes, it is rollout fidelity.

Usage:
    python -I scripts/eval_rollout_fidelity.py --max-states 1200 --n-boot 400
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from kplbp.env.draft import DraftState, HeroTable, apply_meta_override  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, MODELS_DIR, REPORTS_DIR  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import SeqBlendRuntime  # noqa: E402
from bp_decision_aid import LineupAid  # noqa: E402
from eval_search_credible_judge import roc_auc_score, cluster_bootstrap_auc  # noqa: E402


def sample_states(games, table, max_states, seed, rate=0.18):
    """Like eval_search_credible_judge.sample_states but keeps the real lineups."""
    rng = np.random.default_rng(seed)
    out = []
    for _, series in games.groupby("match_id", sort=False):
        used = {}
        for row in series.sort_values("game_no").itertuples(index=False):
            if len(row.bans_blue) < 5 or len(row.bans_red) < 5:
                break
            blue_team, red_team = str(row.blue_team_id), str(row.red_team_id)
            bs = getattr(row, "series_score_blue_before", 0)
            rs = getattr(row, "series_score_red_before", 0)
            state = DraftState(
                hero_table=table, rules_ban_count=5, fearless=True,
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
                if len(out) < max_states and rng.random() < rate:
                    out.append((state.clone(), int(pos), side, kind,
                                str(row.date)[:10], float(row.blue_win),
                                str(row.match_id), picks["blue"], picks["red"]))
                state.apply(pos)
            if not ok:
                break
            used.setdefault(blue_team, set()).update(picks["blue"])
            used.setdefault(red_team, set()).update(picks["red"])
            if len(out) >= max_states:
                return out
    return out


def complete_and_score(state, cand_hid, side, aid, runtime=None, rng=None):
    """Apply candidate, finish the draft, return the judge's P(win) for side."""
    clone = state.clone()
    clone.apply_hero_id(int(cand_hid))
    steps = 0
    while not clone.done and steps < 30:
        if runtime is not None:
            pos = runtime.act(clone, deterministic=True)
        else:
            mask = clone.legal_mask()
            legal = np.flatnonzero(mask)
            pos = int(rng.choice(legal))
        clone.apply(int(pos))
        steps += 1
    if not clone.done:
        return None
    blue, red = clone.final_lineups()
    my, opp = (blue, red) if side == "blue" else (red, blue)
    return float(aid.win_rate(my, opp))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-states", type=int, default=1200)
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--candidates", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-random", type=int, default=4,
                    help="random rollout repetitions per candidate")
    ap.add_argument("--out", type=Path,
                    default=REPORTS_DIR / "rollout_fidelity.json")
    args = ap.parse_args()

    torch.set_num_threads(1)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5)
                  & (games["date"] >= "2026-10-01")
                  & (games["date"] < "2026-11-01")].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    spec_ids = [int(h) for h in json.loads(
        (MODELS_DIR / "feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]]
    table = HeroTable.from_frame(heroes, spec_ids)
    apply_meta_override(table, ROOT / "runs/agent_kpl_v6_rank/hero_meta.npz")
    ppo = DraftPolicy.load(ROOT / "runs/agent_kpl_v6_rank/policy_ppo.pt")
    seq = SeqDraftPolicy.load(ROOT / "runs/agent_kpl_v6_rank/policy_seq.pt")
    runtime = SeqBlendRuntime(ppo=ppo, seq=seq, table=table,
                              seq_weights=(0.9, 0.9, 1.0, 0.6), temperature=0.85)
    aid = LineupAid(MODELS_DIR / "lineup_win_model.json",
                    ROOT / "data/processed/91m/hero_daily.parquet",
                    strict=True, min_pick_rate=0.0)

    states = sample_states(games, table, args.max_states, args.seed)
    print(f"[data] states={len(states)} games={len(set(s[6] for s in states))}", flush=True)
    rows = []
    for i, (state, actual_pos, side, kind, date, blue_win, mid,
            pb, pr) in enumerate(states):
        aid.set_date(date)
        actual_id = int(table.hero_ids[actual_pos])
        my, opp = (pb, pr) if side == "blue" else (pr, pb)
        true_wr = float(aid.win_rate(my, opp))
        actual_win = 1.0 if ((side == "blue" and blue_win == 1.0)
                             or (side == "red" and blue_win == 0.0)) else 0.0
        top = runtime.topk(state, k=args.candidates)
        v6_scores, rnd_scores = {}, {}
        for cand in top:
            hid = int(cand["hero_id"])
            v6_scores[hid] = complete_and_score(state, hid, side, aid, runtime=runtime)
            rnd = [complete_and_score(state, hid, side, aid,
                                      rng=np.random.default_rng(args.seed * 100003
                                                                + i * 101 + int(hid) * 7 + j))
                   for j in range(args.n_random)]
            rnd_scores[hid] = float(np.mean([x for x in rnd if x is not None])) \
                if any(x is not None for x in rnd) else None
        cand_ids = [int(c["hero_id"]) for c in top]
        in_cand = actual_id in cand_ids

        def arm(scores):
            valid = {h: s for h, s in scores.items() if s is not None}
            if not valid:
                return None
            order = sorted(cand_ids, key=lambda h: valid.get(h, -1e9), reverse=True)
            chosen = order[0]
            return {
                "chosen": chosen,
                "actual_score": valid.get(actual_id),
                "chosen_score": valid[chosen],
                "actual_rank": order.index(actual_id) + 1 if in_cand else -1,
                "top1": in_cand and order[0] == actual_id,
                "top3": in_cand and order.index(actual_id) < 3,
            }

        rows.append({
            "match_id": mid, "date": date, "kind": kind, "side": side,
            "actual": actual_id, "in_cand": in_cand,
            "actual_win": actual_win, "true_wr": true_wr,
            "v6": arm(v6_scores), "rnd": arm(rnd_scores),
            "v6_scores": v6_scores, "rnd_scores": rnd_scores,
            "cand_ids": cand_ids,
            "base_top1": in_cand and cand_ids[0] == actual_id,
            "base_top3": in_cand and cand_ids.index(actual_id) < 3,
        })
        if (i + 1) % 100 == 0:
            print(f"[run] {i+1}/{len(states)}", flush=True)

    df = pd.DataFrame(rows)
    cov = df[df.in_cand]

    def auc_of(col, frame=cov):
        sub = frame[frame[col].notna()]
        if len(sub) == 0:
            return {"auc": None, "ci95": None, "n": 0}
        auc, ci = cluster_bootstrap_auc(
            sub["actual_win"].values, sub[col].values,
            sub["match_id"].values, args.n_boot, args.seed)
        return {"auc": auc, "ci95": list(ci), "n": int(len(sub))}

    # actual-action score from each rollout vs outcome (true lineup as reference)
    def score_of(arm_name):
        return cov[arm_name].apply(lambda x: x["actual_score"] if x else None)

    cc = cov.copy()
    cc["v6_actual_score"] = score_of("v6")
    cc["rnd_actual_score"] = score_of("rnd")
    result = {
        "config": {k: (str(v) if isinstance(v, Path) else v)
                   for k, v in vars(args).items()} | {"states": len(states)},
        "judge_auc": {
            "true_final_lineup": auc_of("true_wr"),
            "v6_rollout_of_actual": auc_of("v6_actual_score", cc),
            "random_rollout_of_actual": auc_of("rnd_actual_score", cc),
        },
        "corr_rollout_vs_true": {
            "v6": float(cc[["v6_actual_score", "true_wr"]].dropna().corr().iloc[0, 1]),
            "random": float(cc[["rnd_actual_score", "true_wr"]].dropna().corr().iloc[0, 1]),
        },
        "expert_alignment": {
            "base": {"top1": float(cov.base_top1.mean()), "top3": float(cov.base_top3.mean())},
            "v6_rerank": {"top1": float(cov.v6.apply(lambda x: x["top1"] if x else False).mean()),
                          "top3": float(cov.v6.apply(lambda x: x["top3"] if x else False).mean())},
            "random_rerank": {"top1": float(cov.rnd.apply(lambda x: x["top1"] if x else False).mean()),
                              "top3": float(cov.rnd.apply(lambda x: x["top3"] if x else False).mean())},
        },
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in
                      ("config", "judge_auc", "corr_rollout_vs_true", "expert_alignment")},
                     ensure_ascii=False, indent=2))
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
