"""Rebuild ALL 20 hands per game for series 2026110101 (independent of TaskBuilder set-expansion).

Why: the 86 coach cases span step0-19 (incl. the tri-ban combo-break/gap-block
decisions the user values most), but TaskBuilder only expands the first 4 bans
from the benchmark parquet.  Here we replay demo_data's actual per-hand row
order directly into a DraftState, producing a DecisionTask at every hand.  This
is a V5 development-set reconstruction (the same reviews that define the rules);
never an independent blind test.

No benchmark core code is modified.  We reuse TaskBuilder.table (HeroTable with
lagged meta rates + role_onehot) so tasks are feature-compatible with frozen A05.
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
MATCH_ID = "2026110101"


def hero_name_to_id() -> dict[str, int]:
    df = pd.read_csv("data/kb/hero_roles_133.csv")
    return {str(r.hero_name): int(r.hero_id) for r in df.itertuples()}


def build_table_and_spec():
    builder = TaskBuilder(games_path=resolve_variant_games_path("unfiltered", None))
    spec = TaskSpec(
        name="v5_expert_full", bo=7, ban_count=4, global_bp=True,
        split="forward", as_of_date="2026-11-01", seed=42,
    )
    return builder, spec


MISMATCHES: list[tuple[int, int, str, str]] = []


def rebuild() -> list[DecisionTask]:
    MISMATCHES.clear()
    d = json.loads(DEMO.read_text(encoding="utf-8"))
    series = next(s for s in d["series"] if str(s["match_id"]) == MATCH_ID)
    name2id = hero_name_to_id()
    builder, spec = build_table_and_spec()
    table = builder.table
    pos = {int(h): i for i, h in enumerate(builder.hero_ids)}
    tasks: list[DecisionTask] = []

    as_of = str(series["date"])[:10]
    for g in series["games"]:
        game_no = int(g["game"])
        # Authoritative cross-game used pools come from demo row's own
        # blue/red-tagged seriesUsed (sides swap across games in BO7); do NOT
        # derive team->side ourselves.
        first = g["rows"][0]
        su = first.get("seriesUsed") or {"blue": [], "red": []}
        blue_used = {name2id[str(h)] for h in su.get("blue", []) if str(h) in name2id}
        red_used = {name2id[str(h)] for h in su.get("red", []) if str(h) in name2id}
        # 5-ban era: B R B R bans + B R R B B R picks + R B R B R B bans +
        # R B B R picks = 20 hands, matching demo_data's step0-19 exactly.
        state = DraftState(
            hero_table=table, rules_ban_count=5, fearless=True,
            bo=7, game_index=game_no,
            blue_used=blue_used, red_used=red_used,
        )
        for row in g["rows"]:
            step = int(row["step"])
            if step != state.step:
                # row order must follow the env sequence; fail loudly rather than
                # silently building a misaligned label.
                raise ValueError(
                    f"g{game_no} step mismatch: demo step {step} vs env step {state.step}"
                )
            hid = name2id.get(str(row["actual"]))
            if hid is None:
                raise ValueError(f"g{game_no} s{step}: hero {row['actual']} not in hero table")
            # Coach action is ground truth.  The env's cross-game ban rule 6.2
            # sometimes flags a coach ban as illegal because demo's seriesUsed
            # mixes picks+bans while DraftState.used() counts picks only.  We
            # TRUST the coach and open that hero in the legal mask, recording
            # the mismatch for the report (never silently overwrite).
            mask = state.legal_mask().copy()
            if not mask[state._hero_pos[hid]]:
                MISMATCHES.append((game_no, step, str(row["actual"]), state.current_action))
                mask[state._hero_pos[hid]] = True
            tasks.append(
                DecisionTask(
                    spec=spec,
                    decision_id=f"{MATCH_ID}-g{game_no}-s{step:02d}-{state.current_side}-{state.current_action}",
                    series_id=MATCH_ID,
                    league_id="KPL",
                    side=state.current_side,
                    phase=state.current_action,
                    game_index=game_no,
                    hand_index=step,
                    bo=7,
                    ban_count=5,
                    as_of_date=as_of,
                    snapshot_date=lagged_snapshot_date(as_of, spec.snapshot_lag_days),
                    expert_hero_id=int(hid),
                    expert_index=int(state._hero_pos[hid]),
                    legal_mask=mask,
                    state=state.clone(),
                    meta={"global_bp": True, "order": "demo_actual_replay", "blind": False},
                )
            )
            # Apply coach action even when the env rule 6.2 would reject it:
            # mirror DraftState.apply's bookkeeping without the legality gate.
            action, side = state.current_action, state.current_side
            if action == "pick":
                state.picks(side).append(int(hid))
                if state.fearless:
                    state.used(side).add(int(hid))
            else:
                state.bans(side).append(int(hid))
            state.step += 1
    return tasks


def main() -> None:
    tasks = rebuild()
    print(f"rebuilt {len(tasks)} tasks (expect 6 games x 20 hands = 120)")
    print("sample:", [t.decision_id for t in tasks[:6]])

    cases = json.loads(Path("data/processed/coach_cases.json").read_text(encoding="utf-8"))
    name2id = hero_name_to_id()
    by_id = {t.decision_id: t for t in tasks}
    matched, missing = 0, []
    for c in cases:
        did = f"{c['match_id']}-g{c['game']}-s{c['step']:02d}-{c['side']}-{c['action']}"
        t = by_id.get(did)
        if t is None:
            missing.append((c["game"], c["step"], c["hero"], "no_task"))
        elif name2id.get(str(c["hero"])) != t.expert_hero_id:
            missing.append((c["game"], c["step"], c["hero"], f"label_mismatch->{t.expert_hero_id}"))
        else:
            matched += 1
    print(f"expert cases aligned: {matched}/{len(cases)}")
    for m in missing[:10]:
        print("  MISS", m)


if __name__ == "__main__":
    main()
