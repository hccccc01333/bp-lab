"""Series counterfactual A/B: greedy (series-blind) vs series-aware play.

Both policies drive full simulated BO5/BO7s inside SeriesState (auto side
choice, fearless pools, blind game 7); the OutcomeSimulator decides every
game from the completed draft.  The series-aware policy adds two adjustments
the base blend cannot make by itself:

-  ban: boost heroes the OPPONENT already picked this series (+extra if they
    won with them) -- cross-game denial, aimed at their demonstrated comfort;
-  pick: boost still-legal heroes with high mastery for OUR lineup
    (remaining-pool management).

Objective is series win rate, NOT coach-action agreement.  v0 ruled out rule
injection for coach mimicry; this evaluates whether the same behaviours help
when the metric is winning.

Run:
    python scripts/series_counterfactual.py \
      --history "${KPL_SOURCE_ROOT}/data/history" --seeds 24
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import HeroTable, apply_meta_override  # noqa: E402
from kplbp.env.series import make_series  # noqa: E402
from kplbp.env.simulator import OutcomeSimulator  # noqa: E402
from kplbp.paths import HEROES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import SeqBlendRuntime  # noqa: E402
from evaluate_camp_relation_prior import load_relation_matrices  # noqa: E402
from series_planner_v0 import build_runtime  # noqa: E402


def act(state, runtime, table, team, mode, params, pool_rows, pos_of, gamma, delta):
    draft = state.draft
    logits = runtime.logits(draft)[0]
    obs = draft.observe()
    mask = torch.as_tensor(obs.mask, dtype=torch.bool)
    adj = torch.zeros_like(logits)
    if mode == "aware":
        opp = "B" if team == "A" else "A"
        used = state.used.get(opp, set())
        won = state.won.get(opp, set()) if hasattr(state, "won") else set()
        if str(draft.current_action) == "ban":
            for h in used:
                p = pos_of.get(int(h))
                if p is not None and bool(mask[p]):
                    adj[p] += gamma * (1.5 if int(h) in won else 1.0)
        elif str(draft.current_action) == "pick" and pool_rows is not None:
            legal = mask.nonzero().flatten()
            if len(legal) > 1:
                shares = pool_rows[:, legal].max(dim=0).values
                mean = shares.mean()
                adj[legal] += delta * (shares - mean) * 10.0
    scores = torch.where(mask, logits + adj, torch.full_like(logits, -1e9))
    return int(scores.argmax())


def simulate_series(state, runtime, table, mode_a, mode_b, params, pools, pos_of, gamma, delta):
    while not state.done:
        team = state.current_team
        mode = mode_a if team == "A" else mode_b
        pool_rows = pools.get(team)
        idx = act(state, runtime, table, team, mode, params, pool_rows, pos_of, gamma, delta)
        res = state.step(idx)
        if res.game_over and state.history:
            entry = state.history[-1]
            winner = res.last_game_winner
            win_picks = entry["blue_picks"] if winner == entry["blue_team"] else entry["red_picks"]
            state.won[winner].update(int(x) for x in win_picks)
    return state


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--history", type=Path, required=True)
    ap.add_argument("--league", default="20260004")
    ap.add_argument("--start", default="2026-11-01")
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--gamma", type=float, default=0.3)
    ap.add_argument("--delta", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=Path("reports/series_counterfactual.json"))
    args = ap.parse_args()

    raw = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    runtime, table, desc, lineups, vocab, form_map = build_runtime(Path("runs/agent_kpl_v12_patch"), raw)
    pos_of = {hid: i for i, hid in enumerate(table.hero_ids)}
    simulator = OutcomeSimulator.load(Path("data/models/outcome_ensemble_full.joblib"))

    matches = sorted((args.history / args.league / "matches").glob("*.json"))
    matches = [m for m in matches if str(m.stem)[:8] >= args.start.replace("-", "")]
    print(f"[matches] {len(matches)}", flush=True)

    record = []
    for mp in matches:
        payload = json.loads(mp.read_text(encoding="utf-8"))
        match = payload["match"]
        battles = sorted(payload["battles"], key=lambda b: int(b.get("battle_seq", 0)))
        if not battles or len(battles[0].get("battle_player_list") or []) < 10:
            print(f"[skip] {mp.stem}: no battles yet")
            continue
        g1 = battles[0]
        by_camp: dict[int, list[str]] = {1: [], 2: []}
        for p in g1.get("battle_player_list") or []:
            camp = int(p.get("camp", 0))
            rawname = str(p.get("actual_player_name") or "")
            name = rawname.split(".")[-1] if "." in rawname else rawname
            if name:
                by_camp.setdefault(camp, []).append(name)
        if len(by_camp[1]) != 5 or len(by_camp[2]) != 5:
            print(f"[skip] {mp.stem}: incomplete lineups")
            continue
        pools = {
            "A": runtime.player_pool[torch.tensor([vocab.get(n, 0) for n in by_camp[1]])],
            "B": runtime.player_pool[torch.tensor([vocab.get(n, 0) for n in by_camp[2]])],
        }
        bo = int(match.get("bo", 7))

        for first_blue, mode_a, mode_b in (("A", "aware", "greedy"), ("A", "greedy", "aware")):
            for seed in range(args.seeds):
                state = make_series(table, simulator, bo=bo, seed=1000 + seed,
                                    first_blue=first_blue)
                state.won = {"A": set(), "B": set()}
                state = simulate_series(state, runtime, table, mode_a, mode_b,
                                        None, pools, pos_of, args.gamma, args.delta)
                record.append({
                    "match": mp.stem, "mode_a": mode_a, "mode_b": mode_b, "seed": seed,
                    "series_winner": state.series_winner,
                    "games": state.game_index,
                    "score_a": int(state.score["A"]), "score_b": int(state.score["B"]),
                })
        print(f"[done] {mp.stem}", flush=True)

    aware_wins = sum(1 for r in record
                     if (r["mode_a"] == "aware" and r["series_winner"] == "A")
                     or (r["mode_b"] == "aware" and r["series_winner"] == "B"))
    n = len(record)
    boot = np.random.default_rng(0)
    diffs = np.asarray([1.0 if ((r["mode_a"] == "aware" and r["series_winner"] == "A")
                                or (r["mode_b"] == "aware" and r["series_winner"] == "B")) else 0.0
                        for r in record])
    boots = [diffs[boot.integers(0, n, n)].mean() for _ in range(2000)]
    summary = {
        "n_series": n,
        "aware_series_winrate": aware_wins / n,
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "gamma": args.gamma, "delta": args.delta, "seeds": args.seeds,
        "avg_games": float(np.mean([r["games"] for r in record])),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    args.out.write_text(json.dumps({"summary": summary, "record": record},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
