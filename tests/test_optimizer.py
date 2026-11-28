"""选人优化原型：单纯形、整数性、配合线性化与系数口径的最小回归。"""
from kplbp.optimizer import (LpModel, counter_signals, hero_coefficients,
                             opponent_scenarios, optimize_lineup, pair_synergies,
                             solve_binary, validate_counter_signals)


def test_simplex_handles_mixed_constraint_senses():
    model = LpModel(2)
    model.add({0: 1, 1: 1}, '<=', 2)
    model.add({0: 1}, '=', 1)
    model.add({1: 1}, '>=', 1)
    result = model.solve({0: 3, 1: 2}, maximize=True)
    assert result['status'] == 'optimal'
    assert result['x'] == [1.0, 1.0]
    assert result['value'] == 5.0


def test_simplex_detects_infeasible_model():
    model = LpModel(2)
    model.add({0: 1}, '>=', 2)
    model.add({0: 1}, '<=', 1)
    assert model.solve({0: 1, 1: 1})['status'] == 'infeasible'


def test_branch_and_bound_restores_integrality():
    # LP 松弛最优为 x=(1, 0.5)，整数解只能是 (1, 0)。
    result = solve_binary([3, 2], [({0: 1, 1: 1}, '<=', 1.5)], 2)
    assert result['status'] == 'optimal'
    assert result['value'] == 3.0
    assert abs(result['x'][0] - 1) < 1e-6
    assert abs(result['x'][1]) < 1e-6


def test_hero_coefficients_shrink_small_samples_and_keep_sources_separate():
    games = [
        {'source': 'kpl', 'picks': ['关羽', '镜'], 'result': True},
        {'source': 'kpl', 'picks': ['关羽', '镜'], 'result': False},
        {'source': 'scrim', 'picks': ['甄姬'], 'result': True},
    ]
    coeffs = hero_coefficients(games, source='kpl', prior_games=10)
    assert coeffs['关羽']['games'] == 2
    assert coeffs['关羽']['wins'] == 1
    assert coeffs['关羽']['shrunkWinRate'] == 0.5
    assert coeffs['镜']['shrunkWinRate'] == 0.5
    assert coeffs['甄姬']['games'] == 0          # scrim 局不进 kpl 统计
    assert coeffs['甄姬']['winEdge'] == 0.0      # 无样本时退化为纯能力系数


def test_optimize_lineup_is_integral_and_respects_bans():
    coeffs = {'廉颇': 1.0, '赵云': 2.0, '甄姬': 3.0, '艾琳': 4.0,
              '庄周': 5.0, '张飞': 0.5}
    result = optimize_lineup(coeffs)
    assert result['status'] == 'optimal'
    assert result['objective'] == 15.0
    assert [row['lane'] for row in result['picks']] == [
        '对抗路', '打野', '中路', '发育路', '游走']
    assert len({row['hero'] for row in result['picks']}) == 5

    banned = optimize_lineup(coeffs, banned=['庄周'])
    assert banned['status'] == 'optimal'
    heroes = {row['hero'] for row in banned['picks']}
    assert '庄周' not in heroes
    assert '张飞' in heroes
    assert banned['objective'] == 10.5


def test_continuous_variable_is_not_branched():
    # y 连续，x 为 0/1；y<=x 且目标鼓励 y 取大时，y 应由 x 自动确定。
    result = solve_binary([1, 2], [({0: -1, 1: 1}, '<=', 0)], 2,
                          integral=[True, False])
    assert result['status'] == 'optimal'
    assert result['x'] == [1.0, 1.0]
    assert result['nodes'] == 1


def test_pair_synergies_filters_samples_and_sources():
    games = [
        {'source': 'kpl', 'picks': ['关羽', '赵云', '甄姬', '艾琳', '张飞'], 'result': True},
        {'source': 'kpl', 'picks': ['关羽', '赵云', '甄姬', '艾琳', '张飞'], 'result': True},
        {'source': 'kpl', 'picks': ['廉颇', '镜', '甄姬', '艾琳', '庄周'], 'result': False},
        {'source': 'scrim', 'picks': ['关羽', '赵云', '甄姬', '艾琳', '张飞'], 'result': False},
    ]
    coeffs = hero_coefficients(games, source='kpl')
    synergies = pair_synergies(games, coeffs, source='kpl',
                               min_games=2, prior_games=2)
    pair = ('关羽', '赵云')
    assert synergies[pair]['games'] == 2
    assert synergies[pair]['synergy'] > 0
    assert ('廉颇', '镜') not in synergies         # 仅 1 局，样本不足
    assert len(synergies) <= 80


def test_synergy_can_flip_lineup_and_negative_pair_is_avoided():
    coeffs = {'廉颇': 1.0, '赵云': 2.0, '甄姬': 3.0, '艾琳': 4.0,
              '庄周': 5.0, '张飞': 0.5, '白起': 0.6}
    baseline = optimize_lineup(coeffs)
    assert baseline['objective'] == 15.0

    boost = optimize_lineup(coeffs, synergies={('白起', '张飞'): 10.0})
    heroes = {row['hero'] for row in boost['picks']}
    assert {'白起', '张飞'} <= heroes
    assert boost['objective'] > baseline['objective']
    assert boost['lpBound'] >= boost['objective'] - 1e-6
    assert boost['synergyVariables'] == 1

    avoid = optimize_lineup(coeffs, synergies={('庄周', '甄姬'): -10.0})
    heroes = {row['hero'] for row in avoid['picks']}
    assert not {'庄周', '甄姬'} <= heroes


def game(own, foe, result, source='kpl', day='2026-01-01'):
    return {'source': source, 'date': day, 'picks': own,
            'enemyPicks': foe, 'result': result}


def test_counter_signals_use_both_perspectives_and_sample_threshold():
    own = ['关羽', '赵云', '甄姬', '艾琳', '张飞']
    foe = ['廉颇', '镜', '小乔', '孙尚香', '庄周']
    rows = [game(own, foe, True) for _ in range(3)]
    rows += [game(foe, own, False) for _ in range(3)]
    coeffs = hero_coefficients(rows, source='kpl')
    signals = counter_signals(rows, coeffs, source='kpl', min_games=2, prior_games=2)
    assert signals[('关羽', '廉颇')]['signal'] > 0
    assert signals[('廉颇', '关羽')]['signal'] < 0
    assert ('关羽', '镜') in signals
    assert not any(n < 2 for row in signals.values() for n in [row['games']])


def test_opponent_scenarios_filter_by_frequency_and_bans():
    own = ['关羽', '赵云', '甄姬', '艾琳', '张飞']
    foe = ['廉颇', '镜', '小乔', '孙尚香', '庄周']
    rows = [game(own, foe, True) for _ in range(4)]
    rows += [game(own, ['廉颇', '镜', '小乔', '孙尚香', '太乙真人'], False)]
    scenarios = opponent_scenarios(rows, source='kpl', min_games=3, max_scenarios=5)
    assert len(scenarios) == 1
    assert scenarios[0]['games'] == 4
    assert opponent_scenarios(rows, source='kpl', min_games=3, banned=['廉颇']) == []


def test_robust_maximin_uses_counters_and_excludes_enemy_heroes():
    coeffs = {'廉颇': 1.0, '赵云': 2.0, '甄姬': 3.0, '艾琳': 4.0,
              '庄周': 5.0, '张飞': 0.5, '白起': 0.6,
              '镜': 1.2, '小乔': 1.4, '孙尚香': 1.6}
    scenario = [{'heroes': ['廉颇', '赵云', '甄姬', '艾琳', '庄周'], 'games': 5}]
    plain = optimize_lineup(coeffs, scenarios=scenario)
    heroes = {row['hero'] for row in plain['picks']}
    assert plain['status'] == 'optimal'
    assert not heroes & set(scenario[0]['heroes'])
    assert plain['objective'] == plain['worstCaseScore']

    boosted = optimize_lineup(coeffs, counters={('张飞', '廉颇'): 10.0},
                              scenarios=scenario)
    assert boosted['objective'] == plain['objective'] + 10.0
    assert boosted['scenarioCount'] == 1
    assert boosted['nodes'] >= 1


def test_time_forward_validation_is_descriptive_and_source_safe():
    own = ['关羽', '赵云', '甄姬', '艾琳', '张飞']
    foe = ['廉颇', '镜', '小乔', '孙尚香', '庄周']
    train = ([game(own, foe, True, day='2026-01-01') for _ in range(4)]
             + [game(foe, own, False, day='2026-01-02') for _ in range(4)]
             + [game(own, foe, True, source='scrim', day='2026-01-03')])
    test = [game(own, foe, True, day='2026-02-01')]
    result = validate_counter_signals(train, test, source='kpl',
                                      min_games=2, prior_games=2)
    assert result['trainSignals'] >= 1
    assert result['testDecisions'] >= 1
    assert isinstance(result['generalizes'], bool)
    assert result['positive']['decisions'] >= 1
