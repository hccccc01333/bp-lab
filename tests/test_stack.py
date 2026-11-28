"""Tests for the six-layer decision stack (layers 1-6 + orchestration)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kplbp.env.draft import DraftState, HeroTable
from kplbp.env.series import make_series
from kplbp.env.simulator import ConstantSimulator
from kplbp.rl.response_model import (
    DistributionOpponent, OpponentResponseModel, ResponseConfig,
)
from kplbp.search.mcts import MCTSConfig, MCTSSearch
from kplbp.stack import (
    Backtester, DecisionExplainer, KPLBPStack, SeriesDecision,
    SituationValue, StructuredKnowledge,
)

IDS = tuple(range(105, 115))


@pytest.fixture(scope="module")
def hero_table() -> HeroTable:
    n = len(IDS)
    return HeroTable(
        hero_ids=IDS,
        names=tuple(f"英雄{h}" for h in IDS),
        meta_pick_rate=np.linspace(1.0, 0.1, n).astype(np.float32),
        meta_ban_rate=np.linspace(0.5, 0.05, n).astype(np.float32),
        role_onehot=np.eye(6, dtype=np.float32)[[i % 5 for i in range(n)]],
    )


@pytest.fixture
def kb_root(tmp_path):
    kb = tmp_path / "data/kb"
    proc = tmp_path / "data/processed"
    kb.mkdir(parents=True)
    proc.mkdir(parents=True)
    pd.DataFrame({
        "hero_id": [105, 106, 107],
        "hero_name": ["甲", "乙", "丙"],
        "title": ["A", "B", "C"],
        "official_role": ["坦克", "法师", "刺客"],
        "release_date": ["2020-01-01", "", "2024-06-01"],
        "生存能力": [100, 20, 40],
        "攻击伤害": [30, 10, 90],
        "技能效果": [40, 80, 70],
        "上手难度": [30, 50, 60],
        "skill_names": ["一|二", "三|四", "五|六"],
        "source_url": ["u1", "u2", "u3"],
    }).to_csv(kb / "hero_abilities_official.csv", index=False)
    pd.DataFrame({
        "hero_id": [105, 105, 108],
        "hero_name": ["甲", "甲", "丁"],
        "relation": ["counters", "partner", "countered_by"],
        "rank": [1, 1, 2],
        "other_id": [106, 107, 105],
        "other_name": ["乙", "丙", "丁"],
        "other_role": ["法师", "刺客", "坦克"],
        "note": ["克制说明", "配合说明", "被克制说明"],
        "source_url": ["u1", "u1", "u3"],
    }).to_csv(kb / "hero_relations_official.csv", index=False)
    caps = {c: 0 for c in ("前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动")}
    caps.update({"hero_id": [105, 106, 107], "hero_name": ["甲", "乙", "丙"],
                 "default_role": ["对抗路", "中路", "打野"], "default_style": ["坦", "法", "刺"],
                 "前排": [1, 0, 0], "开团": [1, 0, 0], "控制": [1, 0, 0],
                 "爆发": [0, 1, 1], "持续输出": [0, 1, 0], "消耗": [0, 1, 0]})
    pd.DataFrame(caps).to_csv(kb / "hero_capabilities_133.csv", index=False)
    (kb / "hero_relation_decision_priors_v1.jsonl").write_text("", encoding="utf-8")
    pd.DataFrame({
        "hero_id": [106, 107], "date": ["2025-01-01", "2025-06-01"],
        "version": ["V1", "V2"], "label": [0, 0], "direction": ["加强", "削弱"],
        "content": ["技能调整", "伤害调整"], "changes": [1, 2],
    }).to_parquet(proc / "hero_version_changes.parquet")
    pd.DataFrame({
        "player_hash": ["p1", "p1", "p2"], "hero_id": [105, 106, 105],
        "career_win_rate": [0.6, 0.4, 0.5], "master_score": [2000, 1000, 500],
        "event_time": ["11-01 10", "11-05 10", "10-01 10"],
    }).to_parquet(proc / "camp_player_roles.parquet")
    pd.DataFrame({
        "team1": ["T", "X"], "team2": ["X", "T"], "blue_team": ["T", "X"],
        "date": ["2026-01-01", "2026-02-01"], "bo": [5, 5], "ban_count": [5, 5],
        "picks_blue": [np.array([105, 106, 107, 108, 109]), np.array([105, 106, 107, 108, 109])],
        "picks_red": [np.array([110, 111, 112, 113, 114]), np.array([110, 111, 112, 113, 114])],
        "bans_blue": [np.array([110, 111]), np.array([112, 113])],
        "bans_red": [np.array([108, 109]), np.array([108, 109])],
    }).to_parquet(proc / "games.parquet")
    return tmp_path


@pytest.fixture
def knowledge(kb_root) -> StructuredKnowledge:
    return StructuredKnowledge(root=kb_root)


# ---------------------------------------------------------------- layer 1
def test_structured_knowledge_queries(knowledge):
    assert knowledge.skill(105).name == "甲"
    assert knowledge.skill(106).skills == ("三", "四")
    assert knowledge.counters(105) == (106, 108)
    assert knowledge.countered_by(105) == ()
    assert knowledge.countered_by(108) == (105,)
    assert knowledge.partners(105) == (107,)
    assert knowledge.relation(105, 106) == "counters"
    assert knowledge.synergy(105, 107) == 1.0
    assert knowledge.capabilities(105)[0] == 1.0
    assert [e.version for e in knowledge.version_events(106, as_of="2025-03-01")] == ["V1"]
    assert knowledge.recently_changed(106, "2025-06-15", 180)
    pool = knowledge.player_pool("p1", as_of="2026-11-10")
    assert set(pool) == {105, 106}
    assert pool[105] > pool[106]
    profile = knowledge.team_behavior("T")
    assert profile["n_games"] == 2
    assert profile["pick_freq"][105] == 1  # game 2 team T is on red side
    assert knowledge.as_of_profile(105, "2026-03-01")["role"] == "坦克"


# ---------------------------------------------------------------- layer 2
def test_situation_value_is_bounded_and_caveated(knowledge, hero_table):
    value = SituationValue(knowledge, hero_table, date="2026-03-01")
    a = value.evaluate([105, 107], [106, 108])
    assert -1.0 <= a.advantage <= 1.0
    assert -1.0 <= min(a.power_spikes.values()) <= max(a.power_spikes.values()) <= 1.0
    assert "win probability" in a.caveat
    assert a.win_conditions
    assert value.value_margin([105, 107], [106, 108]) == pytest.approx(a.advantage)
    state = DraftState(hero_table=hero_table)
    assert isinstance(value(state, "blue"), float)


# ---------------------------------------------------------------- layer 3
def test_response_model_distribution_and_fit(hero_table):
    model = OpponentResponseModel(hero_table.hero_ids, ResponseConfig(alpha=0.5))
    model.fit([("ban", 0, 110), ("ban", 0, 110), ("pick", 4, 105)])
    state = DraftState(hero_table=hero_table)
    obs = state.observe()
    p = model.response_distribution(obs)
    assert p.shape == (len(IDS),)
    assert pytest.approx(p.sum(), 1e-9) == 1.0
    assert np.all(p[~obs.mask] == 0)
    top = model.predict_next(obs, 3)
    assert len(top) == 3 and top[0][1] >= top[-1][1]
    opponent = DistributionOpponent(model, deterministic=True)
    assert opponent.act(obs, np.random.default_rng(0)) == int(np.argmax(p))
    assert opponent.act(obs, np.random.default_rng(0)) in np.flatnonzero(obs.mask)


# ---------------------------------------------------------------- layer 4
def test_mcts_returns_legal_deterministic_distribution(knowledge, hero_table):
    value = SituationValue(knowledge, hero_table)
    model = OpponentResponseModel(hero_table.hero_ids)
    search = MCTSSearch(value, model, MCTSConfig(simulations=10, top_k=6, seed=7))
    state = DraftState(hero_table=hero_table)
    r1 = search.search(state)
    r2 = search.search(state.clone())
    assert np.allclose(r1.probs, r2.probs)
    assert r1.visits.sum() == r1.simulations == 10
    assert np.all(r1.probs[~state.legal_mask()] == 0)
    assert pytest.approx(r1.probs.sum(), 1e-6) == 1.0
    assert r1.best_hero_id(hero_table.hero_ids) in state.legal_hero_ids()


# ---------------------------------------------------------------- layer 5
def test_series_resources_and_plan(knowledge, hero_table):
    series = make_series(hero_table, ConstantSimulator(), bo=5, seed=3)
    series.score = {"A": 2, "B": 1}
    series.used["A"] = {105, 106}
    series.used["B"] = {110}
    decision = SeriesDecision(hero_table, knowledge)
    res = decision.resources(series)
    assert res.match_point["A"] is True and res.match_point["B"] is False
    assert 105 not in res.remaining["A"] and 105 in res.remaining["B"]
    assert 0.0 <= res.remaining_strength["A"] <= 2.0
    value = SituationValue(knowledge, hero_table)
    search = MCTSSearch(value, None, MCTSConfig(simulations=6, top_k=5, seed=2))
    plan = decision.plan(series, search_fn=search.search, topk=2)
    assert plan.game_index == 1 and plan.bo == 5
    assert len(plan.options) == 2
    assert all(o.hero_id in series.draft.legal_hero_ids() for o in plan.options)


# ---------------------------------------------------------------- layer 6
def test_explanation_and_backtest(knowledge, hero_table):
    value = SituationValue(knowledge, hero_table)
    model = OpponentResponseModel(hero_table.hero_ids)
    model.fit([("pick", 4, 106)])
    explainer = DecisionExplainer(knowledge, value, model)
    state = DraftState(hero_table=hero_table)
    exp = explainer.explain(state, 105, alternatives=[106, 107], series=None)
    assert exp.hero_id == 105 and exp.reason
    assert {a["hero_id"] for a in exp.alternatives} == {106, 107}
    assert exp.strategy_compare[0]["name"] == "proxy_value"
    assert len(exp.caveats) >= 3
    cases = [(state, 105), (state.clone(), 106)]
    policies = {
        "first": lambda s: [105, 106],
        "second": lambda s: [106, 105],
    }
    results = Backtester().compare(cases, policies)
    assert results["first"].top1 == 0.5 and results["second"].top1 == 0.5
    assert results["first"].top3 == 1.0
    assert results["first"].per_phase["ban"]["n"] == 2


# ------------------------------------------------------------ orchestration
def test_stack_build_and_recommend(kb_root, hero_table):
    stack = KPLBPStack.build(
        hero_table, root=kb_root,
        logged_decisions=[("ban", 0, 110), ("pick", 4, 105)],
        mcts_config=MCTSConfig(simulations=8, top_k=6, seed=11),
    )
    state = DraftState(hero_table=hero_table)
    rec = stack.recommend(state, topk=2)
    assert rec.hero_id in state.legal_hero_ids()
    assert rec.explanation.hero_id == rec.hero_id
    assert rec.as_dict()["score"] >= 0
    series = make_series(hero_table, ConstantSimulator(), bo=3, seed=1)
    plan = stack.plan_series(series)
    assert plan.bo == 3 and 0 <= len(plan.options) <= 3
