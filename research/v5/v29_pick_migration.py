"""V5 rules migrated onto the DEPLOYED v29np PICK head (restricted-pool rerank).

SCOPE (honest, narrow):
  - Only the pick head (v29np, drop_player) is used.  The ban head needs 20
    player-pool features from prematch_games_raw.jsonl (ABSENT) and is NOT used.
    This is NOT a reproduction of the deployed v29np ban+pick system -- that is
    explicitly forbidden by docs/RESEARCH_LAB_V1_V29NP.md (silent substitution).
  - Empty player context is equivalent for the pick head (drop_player), per
    docs/selector_window_sweep_protocol.md §4.3.  fit() is genuine (no stub).
  - V29 scores only a restricted pool (top15 union top15).  Rule priors are added
    INSIDE that candidate pool as a rerank: score' = log(prob) + mu*rule[hero].
  - Evaluation: pick-phase hands only (step4-9, 14-17), Top-3 hit of coach's
    actual pick.  Behavior-consistency; no intent labels; EXPLORATORY.

Question: does the v2 rule prior (esp. pick1 hide_core / lane_swap, pick2 fill)
transfer to a stronger, differently-trained backbone?  This is a MIGRATION test,
not a deployment claim.

Run: set KPL_SOURCE_ROOT to an empty-archive temp dir (done in-script) so the
real serve path loads with an empty player context.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from research.experiments.preflight import _ensure_project_src
_ensure_project_src()

DB = Path("<scrim-project>/data/training.sqlite3")
REPORT = Path("reports/v5_v29_pick_migration.md")
RNG = np.random.default_rng(42)


def setup_empty_source():
    tmp = Path(tempfile.mkdtemp(prefix="v29scrim_"))
    (tmp / "data" / "processed").mkdir(parents=True)
    (tmp / "data" / "processed" / "prematch_games_raw.jsonl").write_text("", encoding="utf-8")
    os.environ["KPL_SOURCE_ROOT"] = str(tmp)


def main():
    setup_empty_source()
    from research.baselines import V29NPPolicy
    from kplbp.bench.tasks import DecisionTask, TaskSpec, lagged_snapshot_date
    from kplbp.env.draft import DraftState
    from research.v5.pick1_game_theory import Pick1GameTheory
    from research.v5.rule_variants import RulePriorV

    policy = V29NPPolicy(ckpt_dir=Path("runs"), device="cpu").fit()
    if policy.status != "ready":
        print("V29 unavailable:", policy.unavailable_reason[:300]); return
    table = policy.stack.runtime.table
    heroes = pd.read_parquet("data/processed/heroes.parquet")
    name2id = {str(k): int(v) for k, v in zip(heroes["hero_name"], heroes["hero_id"])
               if int(v) in set(table.hero_ids)}
    hid = tuple(int(h) for h in table.hero_ids)
    spec = TaskSpec(name="v29_scrim", bo=3, ban_count=4, global_bp=True,
                    split="test", as_of_date="2026-11-30", seed=42)
    gt = Pick1GameTheory(hid)
    d3 = RulePriorV(hid, {"combo_mode": "partner+role"})

    rows = []  # (series, hand, task, rule_v2, rule_v0)
    con = sqlite3.connect(str(DB))
    for bid, body in con.execute('SELECT id, body FROM channels'):
        d = json.loads(body)
        bp = d.get("sources", {}).get("camp", {}).get("bp", {})
        de = bp.get("draftEvents") or []
        if len(de) != 18 or bp.get("ruleProfile") != "draft-18":
            continue
        state = DraftState(hero_table=table, rules_ban_count=4, fearless=False, bo=3, game_index=1)
        first = str(bp.get("firstPick", "left"))
        c2s = {"1": "blue", "2": "red"} if first == "left" else {"1": "red", "2": "blue"}
        for e in de:
            step = int(e["order"]) - 1
            side = c2s[str(e["camp"])]
            if e["action"] == "pick":
                hid_actual = name2id.get(str(e["hero"]))
                if hid_actual is not None and 4 <= step <= 17 and (step <= 9 or step >= 14):
                    # pick-phase hand: build task at this state
                    mask = state.legal_mask().copy()
                    pos = state._hero_pos.get(int(hid_actual))
                    if pos is None:
                        continue
                    if not mask[pos]:
                        mask[pos] = True
                    task = DecisionTask(
                        spec=spec, decision_id=f"{bid}-s{step:02d}", series_id=f"scrim-{bid}",
                        league_id="SCRIM", side=side, phase="pick", game_index=1, hand_index=step,
                        bo=3, ban_count=4, as_of_date="2026-11-30",
                        snapshot_date=lagged_snapshot_date("2026-11-30", spec.snapshot_lag_days),
                        expert_hero_id=int(hid_actual), expert_index=int(pos),
                        legal_mask=mask, state=state.clone(),
                        meta={"order": "scrim", "phase_label": "pick1" if step<=9 else "pick2"},
                    )
                    rule_v2 = 2.0*gt.component(task, "hide_core_early") + 1.0*gt.component(task, "lane_swap")
                    rule_v0 = np.zeros(len(hid))
                    rows.append((f"scrim-{bid}", step, task, rule_v2, rule_v0))
            # advance state
            a = name2id.get(str(e["hero"]))
            if a is None:
                continue
            if e["action"] == "pick":
                state.picks(side).append(int(a))
            else:
                state.bans(side).append(int(a))
            state.step += 1
    print("pick-phase hands:", len(rows))

    def topk(pred, rule, task, mu):
        ids = list(pred.candidate_ids)
        probs = np.array(pred.scores, dtype=np.float64)
        probs = np.maximum(probs, 1e-12)
        # rule bump inside candidate pool
        bump = np.array([rule[task.state._hero_pos[int(h)]] for h in ids])
        s = np.log(probs) + mu * bump
        order = np.argsort(-s)
        top = [ids[i] for i in order[:3]]
        return int(task.expert_hero_id in top)

    out = {"raw": [], "v0": [], "v2": []}
    for series, step, task, rv2, rv0 in rows:
        pred = policy.predict(task)
        out["raw"].append(topk(pred, rv0, task, 0.0))
        out["v0"].append(topk(pred, rv0, task, 1.0))
        out["v2"].append(topk(pred, rv2, task, 1.0))
    perf = {k: round(float(np.mean(v)), 4) for k, v in out.items()}
    print("perf:", perf)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "PICK-ONLY migration test on v29np pick head; NOT deployed v29np reproduction; "
                 "restricted-pool (top15 union) rerank; EXPLORATORY; no claim",
        "n_pick_hands": len(rows), "perf": perf,
        "limitation": "ban head excluded (player-pool asset absent); empty player context "
                      "equivalent for pick head only; candidate pool ~22 heroes",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
