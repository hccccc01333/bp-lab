"""Regression tests for the T03 free-running rollout and T10 peak builder.

These are instrument tests: they check control flow, legality and metric
bookkeeping, not any scientific performance claim.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kplbp.bench.algorithms import AlgorithmContext, registry
from kplbp.bench.rollout import (
    group_games,
    rollout_games,
    sequence_summary,
    to_event_frame,
    to_sequence_frame,
)
from kplbp.bench.tasks import TaskSpec, TaskBuilder, DecisionTask
from kplbp.env.draft import DraftState, HeroTable


def _hero_table(n: int = 24) -> HeroTable:
    ids = tuple(range(1, n + 1))
    roles = np.eye(6, dtype=np.float32)[np.arange(n) % 6]
    return HeroTable(
        hero_ids=ids,
        names=tuple(f"h{i}" for i in ids),
        meta_pick_rate=np.ones(n, dtype=np.float32) / n,
        meta_ban_rate=np.ones(n, dtype=np.float32) / n,
        role_onehot=roles,
    )


def _task(state: DraftState, expert_index: int, spec: TaskSpec) -> DecisionTask:
    return DecisionTask(
        spec=spec,
        decision_id=f"g0-s{state.step:02d}",
        series_id="series-1",
        league_id="test-league",
        side=state.current_side,
        phase=state.current_action,
        game_index=1,
        hand_index=state.step,
        bo=5,
        ban_count=5,
        as_of_date="2026-10-20",
        snapshot_date="2026-10-18",
        expert_hero_id=state.hero_table.hero_ids[expert_index],
        expert_index=expert_index,
        legal_mask=state.legal_mask().copy(),
        state=state.clone(),
        meta={"order": "test_template"},
    )


def _game_tasks(n: int = 24) -> list[DecisionTask]:
    table = _hero_table(n)
    spec = TaskSpec(name="rollout-test", split="test", seed=42)
    state = DraftState(hero_table=table, rules_ban_count=5, fearless=False)
    tasks = []
    # Feed a deterministic legal hero at each slot from the true template.
    for step in range(state.n_steps):
        legal = np.flatnonzero(state.legal_mask())
        expert = int(legal[step % len(legal)])
        tasks.append(_task(state, expert, spec))
        state.apply(expert)
    return tasks


def test_group_games_sorts_by_hand_index() -> None:
    tasks = _game_tasks()
    shuffled = list(reversed(tasks))
    grouped = group_games(shuffled)
    assert list(grouped) == [("series-1", 1)]
    assert [t.hand_index for t in grouped[("series-1", 1)]] == list(range(len(tasks)))


def test_rollout_is_free_running_and_legal() -> None:
    tasks = _game_tasks()
    ctx = AlgorithmContext(table=tasks[0].state.hero_table, hero_ids=tasks[0].state.hero_table.hero_ids)
    events, seqs, diag = rollout_games(tasks, ["uniform_legal"], ctx)
    assert diag["free_running"] is True
    assert len(seqs) == 1
    assert len(events) == len(tasks)
    # Every predicted action must be legal: no contract breach was needed.
    assert all(e["illegal_mask_violations"] == 0 for e in events)
    assert seqs[0]["n_illegal_actions"] == 0
    assert seqs[0]["n_steps"] == len(tasks)
    assert 0.0 <= seqs[0]["candidate_coverage"] <= 1.0
    assert diag["n_rollout_events"] == len(events)


def test_rollout_records_off_policy_misses() -> None:
    tasks = _game_tasks()
    ctx = AlgorithmContext(table=tasks[0].state.hero_table, hero_ids=tasks[0].state.hero_table.hero_ids)
    events, seqs, _ = rollout_games(tasks, ["uniform_legal"], ctx)
    # A uniform policy will deviate from the true template; off-policy steps
    # must be visible via expert_legal rather than silently dropped.
    assert any(e["expert_legal"] == 0 for e in events)
    assert seqs[0]["expert_legal_rate"] < 1.0


def test_sequence_summary_aggregates_per_game_rows() -> None:
    tasks = _game_tasks()
    ctx = AlgorithmContext(table=tasks[0].state.hero_table, hero_ids=tasks[0].state.hero_table.hero_ids)
    _, seqs, _ = rollout_games(tasks, ["uniform_legal"], ctx)
    s = sequence_summary(to_sequence_frame(seqs))
    assert set(s) == {"uniform_legal"}
    assert s["uniform_legal"]["n_games"] == 1
    assert s["uniform_legal"]["full_match_rate"] in (0.0, 1.0)


def test_task_spec_window_override() -> None:
    spec = TaskSpec(name="window-override", window=("2024-01-01", "2025-01-01"))
    assert spec.window == ("2024-01-01", "2025-01-01")
    with pytest.raises(ValueError):
        TaskSpec(name="bad-horizon", horizon="full_game")  # type: ignore[arg-type]


def test_peak_builder_uses_true_global_order(tmp_path) -> None:
    # Minimal synthetic peak parquet: one game, 20 ordered BP rows.
    heroes = pd.DataFrame({
        "hero_id": np.arange(1, 25),
        "hero_name": [f"h{i}" for i in range(1, 25)],
        "pick_rate": np.ones(24) / 24,
        "ban_rate": np.ones(24) / 24,
        "role": ["对抗路"] * 24,
    })
    table = _hero_table(24)
    state = DraftState(hero_table=table, rules_ban_count=5, fearless=False,
                       sequence_template="ranked_5")
    rows = []
    for step in range(state.n_steps):
        legal = np.flatnonzero(state.legal_mask())
        hid = int(table.hero_ids[int(legal[step % len(legal)])])
        rows.append({
            "gameSvr": "1", "gameSeq": "1", "battle_index": 1,
            "global_order": step, "hero_id": hid,
            "kind": state.current_action, "team": state.current_side,
            "phase": state.current_action, "battle_time": "2026-10-20T00:00:00+00:00",
            "masterScore": 2200.0,
        })
        state.apply_hero_id(hid)
    peak_path = tmp_path / "peak.parquet"
    heroes_path = tmp_path / "heroes.parquet"
    pd.DataFrame(rows).to_parquet(peak_path, index=False)
    heroes.to_parquet(heroes_path, index=False)

    from kplbp.bench.peak_tasks import PeakTaskBuilder
    builder = PeakTaskBuilder(peak_path=peak_path, heroes_path=heroes_path)
    built = builder.build(TaskSpec(name="peak-test", window=("2026-10-18", "2026-10-22")))
    assert len(built.tasks) == 20
    assert [t.hand_index for t in built.tasks] == list(range(20))
    assert all(t.meta["order"] == "true_global_order" for t in built.tasks)
    assert not any("reconstructed" in t.meta["order"] for t in built.tasks)
