"""V5 INDEPENDENT BLIND TEST on real scrim BP data (draft-18, 84 games).

Source: D:\\Projects\\KPL训练赛项目\\data\\training.sqlite3, table `channels`.
84 games have full 18-step draftEvents (ban1 4 / pick1 6 / ban2 4 / pick2 4),
hero name+id+lane per hand, firstPick, winner.  This is OUT-OF-DISTRIBUTION for
A05 (trained on KPL draft-20, formal games, <=2026.8): different teams, different
tournament (training scrim), different draft format.  This is the independent
blind set V5 has been missing.

Behavior-consistency test only (label = coach's actual action).  No intent labels.
Three-way: raw A05 / A05+v0 / A05+v2ruleset, per-stage + overall + cluster bootstrap
by game.  EXPLORATORY; the first genuine OOS check of the rule priors.

Format alignment: draft-18 sequence == build_sequence(4):
  ban1 B R B R (0-3) | pick1 B R R B B R (4-9) | ban2 R B R B (10-13) | pick2 R B B R (14-17)
We assign logical hand_index = actual step for rules; ban2 rule fires on steps
10-13 (v5 rule code checks 10<=step<=15, so step14-15 pick2 hands get no ban2
rule because their phase is 'pick' -- we pass a phase-aware flag instead).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from research.experiments.preflight import _ensure_project_src
_ensure_project_src()
from kplbp.bench.tasks import DecisionTask, TaskBuilder, TaskSpec, lagged_snapshot_date
from kplbp.env.draft import DraftState, build_sequence
from research.benchmarks.coach_prediction.benchmark import resolve_variant_games_path
from research.v5.frozen_a05 import FrozenA05
from research.v5.pick1_game_theory import Pick1GameTheory
from research.v5.rule_variants import RulePriorV

DB = Path("<scrim-project>/data/training.sqlite3")
REPORT = Path("reports/v5_blind_scrim.md")
RNG = np.random.default_rng(42)


def hero_name_to_id() -> dict[str, int]:
    df = pd.read_csv("data/kb/hero_roles_133.csv")
    return {str(r.hero_name): int(r.hero_id) for r in df.itertuples()}


def phase_of(step):
    if step <= 3: return "ban1"
    if step <= 9: return "pick1"
    if step <= 13: return "ban2"
    return "pick2"


# draft-18 real step -> draft-20 LOGICAL step, so the hard-coded rule step-ranges
# fire on the right phase.  ban2 is step10-13 in draft-18 but the rule checks
# 10-15; pick2 is step14-17 but fill/counter rules check step>=16.  Mapping pick2
# to 16-19 avoids mis-firing ban2 on pick2 hands (the pick2 drop in v1).
RAW2LOGIC = {i: i for i in range(14)}          # ban1(0-3), pick1(4-9), ban2(10-13)
RAW2LOGIC.update({14: 16, 15: 17, 16: 18, 17: 19})  # pick2 -> logical 16-19


def load_scrim_tasks():
    """Rebuild DecisionTasks from the 82 full draft-18 scrim games."""
    name2id = hero_name_to_id()
    builder = TaskBuilder(games_path=resolve_variant_games_path("unfiltered", None))
    table = builder.table
    con = sqlite3.connect(str(DB))
    rows = con.execute('SELECT id, body FROM channels').fetchall()
    spec = TaskSpec(name="v5_scrim_blind", bo=3, ban_count=4, global_bp=True,
                    split="test", as_of_date="2026-11-30", seed=42)
    tasks = []
    skipped = 0
    for bid, body in rows:
        d = json.loads(body)
        bp = d.get("sources", {}).get("camp", {}).get("bp", {})
        de = bp.get("draftEvents") or []
        if len(de) != 18 or bp.get("ruleProfile") != "draft-18":
            skipped += 1; continue
        m = d.get("match", {})
        as_of = str(m.get("date", ""))[:10] or "2026-11-01"
        # camp 1=blue(left=firstPick), 2=red
        first = str(bp.get("firstPick", "left"))
        camp_to_side = {"1": "blue", "2": "red"} if first == "left" else {"1": "red", "2": "blue"}
        # global BP used set: collect hero ids from earlier games not available here;
        # scrim series grouping is incomplete, so fearless across games is approximated
        # as OFF within our reconstruction (each game independent). This is a limitation.
        state = DraftState(hero_table=table, rules_ban_count=4, fearless=False,
                           bo=3, game_index=1)
        series_id = f"scrim-{bid}"
        for e in de:
            step = int(e["order"]) - 1          # real draft-18 step
            logic = RAW2LOGIC[step]              # logical draft-20 step for rules
            hid = name2id.get(str(e["hero"]))
            if hid is None:
                continue
            mask = state.legal_mask().copy()
            pos = state._hero_pos.get(int(hid))
            if pos is None or not mask[pos]:
                # coach truth overrides env legality (as in demo rebuild)
                if pos is not None:
                    mask[pos] = True
                else:
                    continue
            side = camp_to_side.get(str(e["camp"]), "blue")
            # Clone state, then switch to the draft-20 sequence + LOGICAL step so
            # hard-coded rule step-ranges (ban2=10-15, fill/counter>=16) fire on the
            # correct phase AND current_side/current_action resolve without OOB.
            # picks/bans content stays the real draft-18 accumulation.
            st = state.clone()
            st.sequence = build_sequence(5)
            st.step = logic
            tasks.append(DecisionTask(
                spec=spec,
                decision_id=f"{bid}-s{step:02d}-{side}-{e['action']}",
                series_id=series_id, league_id="SCRIM", side=side,
                phase=e["action"], game_index=1, hand_index=logic,
                bo=3, ban_count=4, as_of_date=as_of,
                snapshot_date=lagged_snapshot_date(as_of, spec.snapshot_lag_days),
                expert_hero_id=int(hid), expert_index=int(pos),
                legal_mask=mask, state=st,
                meta={"global_bp": False, "order": "scrim_draftEvents",
                      "phase_label": phase_of(step), "real_step": step},
            ))
            # apply coach action to the REAL state (keeps hand order intact)
            if e["action"] == "pick":
                state.picks(side).append(int(hid))
            else:
                state.bans(side).append(int(hid))
            state.step += 1
    return tasks, skipped


def main():
    tasks, skipped = load_scrim_tasks()
    print(f"scrim tasks: {len(tasks)} from games; skipped channels: {skipped}")
    a05 = FrozenA05()
    hid = tasks[0].state.hero_table.hero_ids
    d3 = RulePriorV(hid, {"combo_mode": "partner+role"})
    gt = Pick1GameTheory(hid)
    # v2 ruleset (same as v2_ruleset.py)
    rules = {
        "raw": [np.zeros(len(hid)) for _ in tasks],
        "v0": [RulePriorV(hid, {}).priors(t) for t in tasks],
        "v2": [d3.priors(t) + 2.0 * gt.component(t, "hide_core_early")
               + 1.0 * gt.component(t, "lane_swap") for t in tasks],
    }
    rows = []
    for t in tasks:
        rows.append({"series": t.series_id, "step": int(t.hand_index),
                     "phase": t.meta.get("phase_label"), "label": int(t.expert_index),
                     "mask": np.asarray(t.legal_mask, dtype=bool), "z": a05.raw_logits(t)})
    series = sorted(set(r["series"] for r in rows))

    def topk(r, rule):
        z = np.where(r["mask"], r["z"] + rule, -np.inf)
        o = [int(i) for i in np.argsort(-z) if r["mask"][i]]
        return int(r["label"] in o[:3])

    perf = {}
    for name, rule in rules.items():
        c = {k: [0, 0] for k in ["ban1","pick1","ban2","pick2","overall"]}
        for r, ru in zip(rows, rule):
            h = topk(r, ru); p = r["phase"]
            c[p][0]+=1; c[p][1]+=h; c["overall"][0]+=1; c["overall"][1]+=h
        perf[name] = {k: round(v[1]/v[0],4) if v[0] else 0 for k,v in c.items()}
        print(name, perf[name])

    # bootstrap v2 - raw overall by series
    dif=[]
    for _ in range(3000):
        pick = set(RNG.choice(series, size=len(series), replace=True))
        idx=[i for i,r in enumerate(rows) if r["series"] in pick]
        d=np.mean([topk(rows[i], rules["v2"][i]) - topk(rows[i], rules["raw"][i]) for i in idx])
        dif.append(d)
    dif=np.array(dif); lo,hi=np.percentile(dif,[2.5,97.5])
    print(f"v2-raw overall bootstrap: mean={dif.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "INDEPENDENT BLIND TEST on real scrim draft-18 (84 games); behavior-consistency, no intent labels",
        "n_games": len(series), "n_hands": len(rows), "skipped_channels": skipped,
        "limitation": "fearless cross-game approximated OFF (scrim series grouping incomplete); "
                      "A05 trained on draft-20, evaluated on draft-18 (OOS format)",
        "perf": perf,
        "v2_minus_raw_bootstrap": {"mean": float(dif.mean()),"ci_low":float(lo),"ci_high":float(hi)},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
