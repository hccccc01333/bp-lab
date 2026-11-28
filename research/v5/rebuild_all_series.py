"""Rebuild DecisionTasks for ALL 8 demo series (880 hands) for V5 robust validation.

Behavior label = coach's actual action (every hand has it); intent labels only
exist for series 2026110101, so this validation is BEHAVIOR-consistency (Top-3
hit of actual action), not intent.  All 8 series are 11-01..11-08 (OOS for A05,
trained <=Oct).  Rule-variant search was done on 2026110101; validating on the
other 7 is a leave-one-SERIES-out test -- a real cross-series generalization check.

No benchmark core code modified; same replay logic as rebuild_expert_series.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from kplbp.bench.tasks import DecisionTask, TaskBuilder, TaskSpec, lagged_snapshot_date
from kplbp.env.draft import DraftState
from research.benchmarks.coach_prediction.benchmark import resolve_variant_games_path

DEMO = Path("docs/demo/demo_data.json")
MISMATCHES: list[tuple] = []


def hero_name_to_id() -> dict[str, int]:
    df = pd.read_csv("data/kb/hero_roles_133.csv")
    return {str(r.hero_name): int(r.hero_id) for r in df.itertuples()}


def rebuild_all() -> list[DecisionTask]:
    d = json.loads(DEMO.read_text(encoding="utf-8"))
    name2id = hero_name_to_id()
    builder = TaskBuilder(games_path=resolve_variant_games_path("unfiltered", None))
    table = builder.table
    spec = TaskSpec(name="v5_all", bo=7, ban_count=5, global_bp=True,
                    split="forward", as_of_date="2026-11-08", seed=42)
    tasks: list[DecisionTask] = []
    for s in d["series"]:
        mid = str(s["match_id"])
        as_of = str(s["date"])[:10]
        for g in s["games"]:
            game_no = int(g["game"])
            first = g["rows"][0]
            su = first.get("seriesUsed") or {"blue": [], "red": []}
            blue_used = {name2id[str(h)] for h in su.get("blue", []) if str(h) in name2id}
            red_used = {name2id[str(h)] for h in su.get("red", []) if str(h) in name2id}
            state = DraftState(hero_table=table, rules_ban_count=5, fearless=True,
                               bo=7, game_index=game_no,
                               blue_used=blue_used, red_used=red_used)
            for row in g["rows"]:
                step = int(row["step"])
                hid = name2id.get(str(row["actual"]))
                if hid is None:
                    continue
                mask = state.legal_mask().copy()
                pos = state._hero_pos.get(int(hid))
                if pos is None or not mask[pos]:
                    MISMATCHES.append((mid, game_no, step, str(row["actual"])))
                    if pos is not None:
                        mask[pos] = True
                    else:
                        continue
                tasks.append(DecisionTask(
                    spec=spec,
                    decision_id=f"{mid}-g{game_no}-s{step:02d}-{state.current_side}-{state.current_action}",
                    series_id=mid, league_id="KPL", side=state.current_side,
                    phase=state.current_action, game_index=game_no, hand_index=step,
                    bo=7, ban_count=5, as_of_date=as_of,
                    snapshot_date=lagged_snapshot_date(as_of, spec.snapshot_lag_days),
                    expert_hero_id=int(hid), expert_index=int(pos),
                    legal_mask=mask, state=state.clone(),
                    meta={"global_bp": True, "order": "demo_actual_replay"},
                ))
                # apply coach action (bypass env legality gate, coach is truth)
                action, side = state.current_action, state.current_side
                if action == "pick":
                    state.picks(side).append(int(hid))
                    if state.fearless:
                        state.used(side).add(int(hid))
                else:
                    state.bans(side).append(int(hid))
                state.step += 1
    return tasks


if __name__ == "__main__":
    tasks = rebuild_all()
    from collections import Counter
    print("total tasks:", len(tasks))
    print("per series:", dict(Counter(t.series_id for t in tasks)))
    print("mismatches:", len(MISMATCHES), "sample", MISMATCHES[:5])
