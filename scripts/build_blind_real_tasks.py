"""S10: build the six REAL game-7 blind-pick BATCH decisions.

Read-only with respect to the existing project.  The only file this module
writes is ``reports/bench_blind_real/blind_real_tasks.json``.

What a "batch decision" is here
-------------------------------
The 2026-11 archive stores a partial ``bp_list`` for game 7 of a BO7 (5/6/9
records, not 20) and the ten final heroes in ``battle_player_list``.  Per the
preregistration (``docs/prereg_s10_blind_g7_real.md``) each side's five final
heroes form ONE simultaneous batch decision; the order inside that batch is a
modelling device and is deliberately ignored (targets are a set).

For each of the 3 matches we emit 2 batch tasks (camp 1 = "blue", camp 2 =
"red"; the side label is only a naming convention under simultaneity):

* targets      = the five hero ids of that camp in ``battle_player_list`` of
                 battle_seq == 7 (verified to be a 5-element set, in hero table);
* used pool    = the union of that TEAM's heroes from battles 1..6, keyed by
                 ``team_id`` because camps swap sides between games (global BP
                 / fearless pools belong to teams, not to blue/red);
* legal set    = every hero-table id minus the team's used pool;
* state        = a fresh ``BlindPickState`` (step 0, no own picks, no opponent
                 picks modelled), so the batch scorer fills all five slots at
                 once from the custom task mask.

IMPORTANT (measured, not assumed): because actual 巅峰对决 allows heroes to be
reused across a series, many real game-7 targets fall INSIDE the prior-6-game
used pool and are therefore outside the prereg legal set.  We keep the prereg
definition and report the resulting recall ceiling explicitly in the analysis;
we never silently drop or relabel those targets.

Run:  python -B scripts/build_blind_real_tasks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.dont_write_bytecode = True  # do not create __pycache__ outside the write scope

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from kplbp.bench.tasks import DecisionTask, TaskBuilder, TaskSpec, lagged_snapshot_date  # noqa: E402
from kplbp.env.blind import BlindPickState  # noqa: E402

ARCHIVE_DIR = Path("<external-winrate-project>/data/history/20260004/matches")
MATCH_IDS: tuple[str, ...] = ("2026110101", "2026110501", "2026110801")
OUT_DIR = ROOT / "reports" / "bench_blind_real"
TASKS_JSON = OUT_DIR / "blind_real_tasks.json"

PREREG = "docs/prereg_s10_blind_g7_real.md"


def load_match(match_id: str) -> dict[str, Any]:
    """Load one archived match JSON (utf-8, possibly with mojibake names)."""
    path = ARCHIVE_DIR / f"{match_id}.json"
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if data["match"]["match_id"] != match_id:
        raise ValueError(f"{path.name}: match_id mismatch")
    return data


def team_of(battle: dict[str, Any], camp: str) -> str:
    """Team id occupying ``camp`` (1/2) in a battle; camps swap across games."""
    return str(battle[f"camp{camp}"]["team_id"])


def used_pools_from_prior_games(match: dict[str, Any]) -> dict[str, set[int]]:
    """Team-keyed hero pools from battles 1..6 (the global-BP used pool)."""
    used: dict[str, set[int]] = {}
    seen_seq: set[int] = set()
    for battle in match["battles"]:
        seq = int(battle["battle_seq"])
        if seq > 6:
            continue
        if seq in seen_seq:
            raise ValueError(f"duplicate battle_seq={seq}")
        seen_seq.add(seq)
        for player in battle["battle_player_list"]:
            camp = str(player["camp"])
            tid = str(player["team_id"])
            if tid != team_of(battle, camp):
                raise ValueError(f"battle_seq={seq}: player team/camp mismatch")
            used.setdefault(tid, set()).add(int(player["hero_id"]))
    if seen_seq != {1, 2, 3, 4, 5, 6}:
        raise ValueError(f"expected battles 1..6, got {sorted(seen_seq)}")
    if any(len(v) != 30 for v in used.values()):
        raise ValueError(f"expected 30 used heroes per team, got {[len(v) for v in used.values()]}")
    return used


def find_blind_game7(match: dict[str, Any]) -> dict[str, Any]:
    """The single battle with battle_seq=7 and len(bp_list)!=20."""
    found = [
        b for b in match["battles"]
        if int(b["battle_seq"]) == 7 and len(b.get("bp_list", [])) != 20
    ]
    if len(found) != 1:
        raise ValueError(f"expected exactly one real blind g7, got {len(found)}")
    return found[0]


def final_lineup(battle: dict[str, Any], camp: str) -> list[int]:
    """Sorted final five hero ids of one camp in ``battle_player_list``."""
    heroes = sorted({int(p["hero_id"]) for p in battle["battle_player_list"]
                     if str(p["camp"]) == str(camp)})
    if len(heroes) != 5:
        raise ValueError(f"camp {camp}: expected 5 final heroes, got {heroes}")
    return heroes


def build_all() -> tuple[TaskBuilder, list[DecisionTask], list[dict[str, Any]]]:
    """Return (builder, 6 batch tasks, JSON-serialisable descriptors).

    ``builder`` carries the same HeroTable/GamesParquet assets the analysis
    script needs for ``meta_prior`` and ``recent_window_prior``; both tasks and
    descriptors are produced from one pass so the report cannot drift from the
    evaluated tasks.
    """
    builder = TaskBuilder()
    hero_ids: tuple[int, ...] = builder.hero_ids
    table = builder.table
    pos = {int(h): i for i, h in enumerate(hero_ids)}
    hero_set = set(hero_ids)

    tasks: list[DecisionTask] = []
    records: list[dict[str, Any]] = []

    for match_id in MATCH_IDS:
        match = load_match(match_id)
        g7 = find_blind_game7(match)
        used = used_pools_from_prior_games(match)
        as_of = str(match["match"]["start_time"])[:10]
        league_id = str(match["match"]["league_id"])
        battle_id = str(g7["battle_id"])
        bp_len = len(g7.get("bp_list", []))
        camps_teams = {str(c): team_of(g7, str(c)) for c in (1, 2)}
        if set(camps_teams.values()) - set(used):
            raise ValueError(f"{match_id}: g7 team missing from used pools")

        for camp in ("1", "2"):
            tid = camps_teams[camp]
            targets = final_lineup(g7, camp)
            if not set(targets) <= hero_set:
                raise ValueError(f"{match_id} camp{camp}: target outside hero table")
            used_team = sorted(used[tid])
            legal_ids = [int(h) for h in hero_ids if int(h) not in used[tid]]
            mask = np.array([int(h) not in used[tid] for h in hero_ids], dtype=bool)
            if int(mask.sum()) != len(legal_ids) or len(legal_ids) < 2:
                raise ValueError(f"{match_id} camp{camp}: bad legal mask")

            spec = TaskSpec(
                name="s10_blind_real", split="forward", bo=7, ban_count=0,
                global_bp=True, blind_game7=True, info_mode="blind",
                horizon="single_hand", as_of_date=as_of, snapshot_lag_days=2,
                recent_window_days=60,
            )
            state = BlindPickState(
                hero_table=table, bo=7, game_index=7,
                series_score_blue=3, series_score_red=3, step=0,
            )
            side = "blue" if camp == "1" else "red"
            batch_id = f"{match_id}-g7-camp{camp}-{tid}"
            task = DecisionTask(
                spec=spec,
                decision_id=f"{batch_id}-batch",
                series_id=match_id,
                league_id=league_id,
                side=side,
                phase="pick",
                game_index=7,
                hand_index=0,  # one representative simultaneous slot
                bo=7,
                ban_count=0,
                as_of_date=as_of,
                snapshot_date=lagged_snapshot_date(as_of, 2),
                expert_hero_id=-1,  # batch labels are a SET, not one expert action
                expert_index=-1,
                legal_mask=mask,
                state=state,
                meta={
                    "blind": True,
                    "batch": True,
                    "target_hero_ids": targets,
                    "used_pool_hero_ids": used_team,
                    "camp": int(camp),
                    "team_id": tid,
                    "match_id": match_id,
                    "battle_id": battle_id,
                    "g7_bp_list_len": bp_len,
                    "n_prior_games": 6,
                    "n_legal_targets": sum(1 for h in targets if h in pos and mask[pos[h]]),
                    "side_is_labelling_device": True,
                },
            )
            tasks.append(task)
            records.append({
                "batch_id": batch_id,
                "match_id": match_id,
                "battle_id": battle_id,
                "camp": int(camp),
                "side_label": side,
                "team_id": tid,
                "as_of_date": as_of,
                "g7_bp_list_len": bp_len,
                "target_hero_ids": targets,
                "used_pool_hero_ids": used_team,
                "n_used_pool": len(used_team),
                "legal_hero_ids": legal_ids,
                "n_legal_actions": len(legal_ids),
                "n_targets": len(targets),
                "n_legal_targets": sum(1 for h in targets if h in pos and mask[pos[h]]),
                "max_achievable_top5_recall": sum(
                    1 for h in targets if h in pos and mask[pos[h]]
                ) / len(targets),
                "note": (
                    "targets are the set of 5 final heroes; order ignored; "
                    "opponent simultaneous picks are NOT modelled"
                ),
            })

    if len(tasks) != 6:
        raise ValueError(f"expected 6 batch tasks, got {len(tasks)}")
    return builder, tasks, records


def main() -> None:
    _, _, records = build_all()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": {
            "prereg": PREREG,
            "n_batches": len(records),
            "hero_table": "data/processed/heroes.parquet via HeroTable",
            "legal_set": "hero table ids minus that TEAM's heroes from battles 1..6",
            "target_set": "camp's 5 final heroes in g7 battle_player_list (order ignored)",
            "state": "fresh BlindPickState, step 0, no opponent picks modelled",
            "expert_hero_id": -1,
            "expert_index": -1,
        },
        "batches": records,
    }
    with TASKS_JSON.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    print(f"[build] wrote {TASKS_JSON}")
    print(f"[build] {len(records)} batch decisions from {len(MATCH_IDS)} matches")
    for r in records:
        print(
            f"  {r['batch_id']}: targets={r['target_hero_ids']} "
            f"legal={r['n_legal_actions']} legal_targets={r['n_legal_targets']}/5 "
            f"max_top5_recall={r['max_achievable_top5_recall']:.3f}"
        )


if __name__ == "__main__":
    main()
