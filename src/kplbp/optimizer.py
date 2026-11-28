"""0-1 整数规划选人原型：P0 基线 / P1 稀疏配合 / P2 鲁棒对手（非教练结论）。

模型（对应「我有一计」的线性化版本）：
    变量 x[h, lane] ∈ {0, 1}：英雄 h 打位置 lane
    P0 目标 max Σ c[h] · x[h, lane]
    P1 加入 Σ s[ij] · y[ij]，y = x_i · x_j（线性化，y 连续）
    P2 加入 v ≤ 各历史对手场景得分，并最大化 v（鲁棒 maximin）
    约束 每路恰好 1 人；每英雄最多 1 路；禁用英雄不进入变量

求解器：自带两阶段单纯形 + 0-1 分支定界（无第三方依赖）。
注意：
- 单纯形只解 LP 松弛；非整数时靠分支定界恢复整数性。P0 是二分匹配结构
  （全幺模），根节点通常已整数；P1 的 LP 松弛出现分数解（见 docs）。
- 胜率 / 配合 / 克制都是描述性统计，不是因果强度；训练赛与 KPL 不混算。
- P2 时间外检验显示克制信号未泛化（本仓库数据增益 -1.1pp），只作方法学演示。
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path

from kplbp.optimizer_data import (CAPABILITIES, HERO_ARCHETYPES,
                                  HERO_CAPABILITIES, LANES)

EPS = 1e-8


def _wilson(wins: int, games: int, *, z: float = 1.96):
    """Wilson 95% interval in percent; None when there are no games."""
    if games <= 0:
        return None
    p = wins / games
    z2 = z * z
    den = 1 + z2 / games
    center = (p + z2 / (2 * games)) / den
    half = z * (p * (1 - p) / games + z2 / (4 * games * games)) ** 0.5 / den
    return [round(max(0.0, center - half) * 100, 1),
            round(min(1.0, center + half) * 100, 1)]


def load_games(path=None, *, source='kpl'):
    """Read processed games.parquet into normalized team-game rows.

    Each match yields two perspectives (blue and red). Only observed picks,
    bans and results are used; no draft order is reconstructed.
    """
    import pandas as pd

    path = Path(path) if path else Path(__file__).resolve().parents[2] / 'data' / 'processed' / 'games.parquet'
    frame = pd.read_parquet(path)

    def names(value):
        if value is None:
            return []
        try:
            return [str(h) for h in value]
        except TypeError:
            return []

    rows = []
    for _, game in frame.iterrows():
        result = game.get('blue_win')
        if result is None or pd.isna(result):
            continue
        date = str(game.get('date') or '')[:10]
        for own, foe, own_bans, foe_bans, won in (
                ('picks_blue_names', 'picks_red_names', 'bans_blue_names', 'bans_red_names', bool(result)),
                ('picks_red_names', 'picks_blue_names', 'bans_red_names', 'bans_blue_names', not bool(result))):
            picks, enemy = names(game.get(own)), names(game.get(foe))
            if len(picks) != 5 or len(enemy) != 5:
                continue
            rows.append({
                'id': str(game.get('battle_id') or ''),
                'date': date,
                'source': source,
                'picks': picks,
                'enemyPicks': enemy,
                'bans': names(game.get(own_bans)),
                'enemyBans': names(game.get(foe_bans)),
                'result': won,
            })
    return rows


class LpModel:
    """小型稠密 LP：min/max c·x, Ax {<=,=,>=} b, x >= 0；两阶段单纯形。"""

    def __init__(self, n_vars: int):
        if n_vars < 0:
            raise ValueError('变量数不能为负')
        self.n = n_vars
        self.rows: list[tuple[dict[int, float], str, float]] = []

    def add(self, coeffs: dict[int, float], sense: str, rhs: float) -> 'LpModel':
        if sense not in ('<=', '=', '>='):
            raise ValueError('约束符号只能是 <=, =, >=')
        self.rows.append((dict(coeffs), sense, float(rhs)))
        return self

    def solve(self, objective: dict[int, float] | list[float], *, maximize: bool = True):
        n0 = self.n
        if isinstance(objective, dict):
            obj = [float(objective.get(j, 0.0)) for j in range(n0)]
        else:
            obj = [float(objective[j]) for j in range(n0)]
        rows = []
        for coeffs, sense, rhs in self.rows:
            if rhs < -EPS:                      # RHS 必须非负才能起步
                coeffs = {j: -v for j, v in coeffs.items()}
                rhs = -rhs
                sense = {'<=': '>=', '>=': '<=', '=': '='}[sense]
            rows.append((coeffs, sense, rhs))

        extra = sum(1 if s == '<=' else (2 if s == '>=' else 1) for _, s, _ in rows)
        n_total = n0 + extra
        tableau = [[0.0] * (n_total + 1) for _ in rows]
        basis = [-1] * len(rows)
        artificials: set[int] = set()
        col = n0
        for i, (coeffs, sense, rhs) in enumerate(rows):
            for j, v in coeffs.items():
                if j < 0 or j >= n0:
                    raise IndexError(f'约束引用了不存在的变量 {j}')
                tableau[i][j] = float(v)
            tableau[i][-1] = rhs
            if sense == '<=':
                tableau[i][col] = 1.0
                basis[i] = col
                col += 1
            elif sense == '>=':
                tableau[i][col] = -1.0          # 剩余变量
                col += 1
                tableau[i][col] = 1.0
                basis[i] = col
                artificials.add(col)
                col += 1
            else:
                tableau[i][col] = 1.0
                basis[i] = col
                artificials.add(col)
                col += 1

        phase1_cost = [1.0 if j in artificials else 0.0 for j in range(n_total)]
        allowed1 = set(range(n_total))
        if _simplex(tableau, basis, phase1_cost, allowed1) != 'optimal':
            return {'status': 'infeasible', 'x': None, 'value': None}
        if sum(phase1_cost[b] * tableau[i][-1] for i, b in enumerate(basis)) > 1e-7:
            return {'status': 'infeasible', 'x': None, 'value': None}

        # 让人工变量退出基，之后禁止它们再进入。
        for i, b in enumerate(basis):
            if b not in artificials:
                continue
            # RHS 此时为 0，负系数也可作主元（换出后 RHS 仍为 0），否则人工变量
            # 会留在基里并在第二阶段主元变换中变成正数，破坏原约束。
            candidate = next((j for j in range(n_total)
                              if j not in artificials and abs(tableau[i][j]) > EPS), None)
            if candidate is None:
                continue                        # 冗余行，保留但保持为 0
            _pivot(tableau, basis, i, candidate)

        sign = -1.0 if maximize else 1.0       # 内核恒为最小化
        phase2_cost = [sign * v for v in obj] + [0.0] * (n_total - n0)
        allowed2 = set(range(n_total)) - artificials
        status = _simplex(tableau, basis, phase2_cost, allowed2)
        if status != 'optimal':
            return {'status': status, 'x': None, 'value': None}
        x = [0.0] * n0
        for i, b in enumerate(basis):
            if b < n0:
                x[b] = tableau[i][-1]
        if any(v < -1e-6 for v in x):
            return {'status': 'infeasible', 'x': None, 'value': None}
        return {'status': 'optimal', 'x': x,
                'value': sum(obj[j] * x[j] for j in range(n0))}


def _pivot(tableau, basis, row: int, col: int) -> None:
    pivot = tableau[row][col]
    tableau[row] = [v / pivot for v in tableau[row]]
    for i, other in enumerate(tableau):
        if i == row:
            continue
        factor = other[col]
        if abs(factor) > EPS:
            tableau[i] = [a - factor * b for a, b in zip(other, tableau[row])]
    basis[row] = col


def _simplex(tableau, basis, cost, allowed):
    """Bland 规则避免循环；返回 optimal / unbounded。"""
    m = len(tableau)
    n = len(cost) - 1
    while True:
        basic_cost = [cost[b] for b in basis]
        enter = None
        for j in range(n):
            if j not in allowed:
                continue
            reduced = cost[j] - sum(basic_cost[i] * tableau[i][j] for i in range(m))
            if reduced < -EPS:
                enter = j                      # Bland：取最小下标
                break
        if enter is None:
            return 'optimal'
        leave, best = None, None
        for i in range(m):
            a = tableau[i][enter]
            if a > EPS:
                ratio = tableau[i][-1] / a
                if (best is None or ratio < best - EPS or
                        (abs(ratio - best) <= EPS and basis[i] < basis[leave])):
                    best, leave = ratio, i
        if leave is None:
            return 'unbounded'
        _pivot(tableau, basis, leave, enter)


def solve_binary(c, rows, n: int, *, maximize: bool = True, node_limit: int = 5000,
                 integral=None, upper=None):
    """分支定界：LP 松弛 + 对分数变量分叉。

    integral 标记哪些变量必须是 0/1；未标记的变量（例如配合项 y=x_i·x_j 的
    线性化变量）保持连续，由整数 x 参与约束后自动取 0/1。
    upper 可给连续变量（例如鲁棒目标 v）更大的上界，默认全部 1。
    """
    c = [float(v) for v in c]
    integral = [True] * n if integral is None else [bool(v) for v in integral]
    upper = [1.0] * n if upper is None else [float(v) for v in upper]
    best_value = -float('inf') if maximize else float('inf')
    best_x = None
    nodes = 0
    root_bound = None
    status = 'optimal'
    stack: list[dict[int, float]] = [{}]
    while stack:
        fixed = stack.pop()
        nodes += 1
        if nodes > node_limit:
            status = 'node_limit'
            break
        model = LpModel(n)
        for j in range(n):
            model.add({j: 1.0}, '<=', upper[j])
        for j, v in fixed.items():
            model.add({j: 1.0}, '=', v)
        for coeffs, sense, rhs in rows:
            model.add(coeffs, sense, rhs)
        lp = model.solve(c, maximize=maximize)
        if lp['status'] != 'optimal':
            continue
        bound = lp['value']
        if nodes == 1:
            root_bound = bound
        if best_x is not None and ((bound <= best_value + EPS) if maximize
                                   else (bound >= best_value - EPS)):
            continue
        x = lp['x']
        fractional = [j for j in range(n) if integral[j]
                      and x[j] > 1e-6 and x[j] < 1 - 1e-6]
        if not fractional:
            if (best_x is None or (maximize and bound > best_value) or
                    (not maximize and bound < best_value)):
                best_value, best_x = bound, x
            continue
        j = max(fractional, key=lambda k: min(x[k], 1 - x[k]))
        stack.append({**fixed, j: 0.0})
        stack.append({**fixed, j: 1.0})
    if best_x is None and status == 'optimal':
        status = 'infeasible'
    return {'status': status, 'x': best_x, 'value': best_value if best_x else None,
            'nodes': nodes, 'rootBound': root_bound}


def hero_coefficients(games, *, source='kpl', capability_weight=0.5,
                      win_weight=0.5, prior_games=20, prior_win=0.5):
    """按数据源分别统计英雄系数：能力标签占比 + Beta 收缩后的胜率优势。

    games 是 ``bp_intelligence.normalize_*`` 输出的队-局行。训练赛与 KPL
    只在 source 一致时混合；胜率样本不足时收缩到 prior_win，不产生极端系数。
    """
    if not 0 <= capability_weight <= 1 or not 0 <= win_weight <= 1:
        raise ValueError('权重必须在 [0, 1]')
    stats = defaultdict(lambda: [0, 0])             # hero -> [decided, wins]
    for game in games or []:
        if source and game.get('source') != source:
            continue
        if game.get('result') is None:
            continue
        for hero in set(game.get('picks') or []):
            stats[hero][0] += 1
            stats[hero][1] += int(bool(game['result']))
    out = {}
    for hero in sorted(set(HERO_CAPABILITIES) | set(stats)):
        tags = HERO_CAPABILITIES.get(hero, ())
        capability = len(tags) / len(CAPABILITIES) if CAPABILITIES else 0.0
        n, w = stats.get(hero, (0, 0))
        shrunk = (w + prior_games * prior_win) / (n + prior_games)
        win_edge = 2 * (shrunk - 0.5)
        out[hero] = {
            'coefficient': round(capability_weight * capability + win_weight * win_edge, 4),
            'capability': round(capability, 4),
            'winEdge': round(win_edge, 4),
            'shrunkWinRate': round(shrunk, 4),
            'games': n,
            'wins': w,
            'interval': _wilson(w, n),
        }
    return out


def pair_synergies(games, coefficients=None, *, source='kpl', min_games=30,
                   prior_games=8, synergy_weight=1.0, max_pairs=80):
    """双人组合相对「个体胜率相加」基线的超出信号（描述性，不是因果协同）。

    仅统计同一 source、结果已知的局；样本 < min_games 的组合丢弃；最终只保留
    |signal| 最大的 max_pairs 对，避免把 P1 的稠密双线性模型塞进求解器。
    """
    if coefficients is None:
        coefficients = hero_coefficients(games, source=source)

    def rate(row):
        if isinstance(row, dict):
            return float(row.get('shrunkWinRate', 0.5))
        return float(row)

    baseline = {hero: rate(row) for hero, row in coefficients.items()}
    stats = defaultdict(lambda: [0, 0])                 # pair -> [decided, wins]
    for game in games or []:
        if source and game.get('source') != source:
            continue
        if game.get('result') is None:
            continue
        picks = sorted(set(game.get('picks') or []))
        if len(picks) != 5:
            continue
        for pair in combinations(picks, 2):
            stats[pair][0] += 1
            stats[pair][1] += int(bool(game['result']))
    out = {}
    for (a, b), (n, wins) in stats.items():
        if n < min_games or a not in baseline or b not in baseline:
            continue
        expected = (baseline[a] + baseline[b]) / 2
        shrunk = (wins + expected * prior_games) / (n + prior_games)
        signal = 2 * (shrunk - expected)
        out[(a, b)] = {
            'synergy': round(synergy_weight * signal, 4),
            'games': n,
            'wins': wins,
            'pairWinRate': round(shrunk, 4),
            'reference': round(expected, 4),
            'signal': round(signal, 4),
        }
    ranked = sorted(out.items(),
                    key=lambda kv: (-abs(kv[1]['signal']), -kv[1]['games'], kv[0]))
    return dict(ranked[:max_pairs])


def counter_signals(games, coefficients=None, *, source='kpl', min_games=30,
                    prior_games=8, counter_weight=1.0, max_pairs=60):
    """我方英雄 i 对敌方英雄 j 的跨阵营胜率信号（描述性，不是因果克制）。

    队-局行已含双方视角：同一局既计 (我方 i vs 敌方 j)，也计反向视角。
    基线取 (我方 i 自身胜率 + (1 - 敌方 j 自身胜率))/2。
    """
    if coefficients is None:
        coefficients = hero_coefficients(games, source=source)

    def rate(row):
        if isinstance(row, dict):
            return float(row.get('shrunkWinRate', 0.5))
        return float(row)

    baseline = {hero: rate(row) for hero, row in coefficients.items()}
    stats = defaultdict(lambda: [0, 0])                 # (mine, foe) -> [decided, wins]
    for game in games or []:
        if source and game.get('source') != source:
            continue
        if game.get('result') is None:
            continue
        own, foe = set(game.get('picks') or []), set(game.get('enemyPicks') or [])
        if len(own) != 5 or len(foe) != 5:
            continue
        for mine in own:
            for enemy in foe:
                stats[(mine, enemy)][0] += 1
                stats[(mine, enemy)][1] += int(bool(game['result']))
    out = {}
    for (mine, enemy), (n, wins) in stats.items():
        if n < min_games or mine not in baseline or enemy not in baseline:
            continue
        expected = (baseline[mine] + (1 - baseline[enemy])) / 2
        shrunk = (wins + expected * prior_games) / (n + prior_games)
        signal = 2 * (shrunk - expected)
        out[(mine, enemy)] = {
            'counter': round(counter_weight * signal, 4),
            'games': n,
            'wins': wins,
            'pairWinRate': round(shrunk, 4),
            'reference': round(expected, 4),
            'signal': round(signal, 4),
        }
    ranked = sorted(out.items(),
                    key=lambda kv: (-abs(kv[1]['signal']), -kv[1]['games'], kv[0]))
    return dict(ranked[:max_pairs])


def opponent_scenarios(games, *, source='kpl', min_games=3, max_scenarios=30,
                       banned=()):
    """从历史对手阵容里取高频场景，作为鲁棒优化的有限对手集合。"""
    excluded = set(banned)
    counts = defaultdict(int)
    for game in games or []:
        if source and game.get('source') != source:
            continue
        lineup = tuple(sorted(set(game.get('enemyPicks') or [])))
        if len(lineup) != 5 or excluded & set(lineup):
            continue
        counts[lineup] += 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{'heroes': list(heroes), 'games': n}
            for heroes, n in ranked if n >= min_games][:max_scenarios]


def validate_counter_signals(train_games, test_games, *, source='kpl',
                             min_games=30, prior_games=8):
    """时间外验证：训练期学到的克制信号在未见比赛里是否仍有胜率区分度。

    每局对每个我方英雄取「与敌方对位中 |signal| 最大」的一条信号，按正负
    分组统计胜率；同局多个英雄的决策相关，只作描述性检验，不作因果结论。
    """
    coeffs = hero_coefficients(train_games, source=source)
    signals = counter_signals(train_games, coeffs, source=source,
                              min_games=min_games, prior_games=prior_games)
    buckets = {'positive': [0, 0], 'negative': [0, 0], 'none': [0, 0]}
    for game in test_games or []:
        if source and game.get('source') != source:
            continue
        if game.get('result') is None:
            continue
        own, foe = set(game.get('picks') or []), set(game.get('enemyPicks') or [])
        if len(own) != 5 or len(foe) != 5:
            continue
        for mine in own:
            options = [signals[(mine, enemy)]['signal']
                       for enemy in foe if (mine, enemy) in signals]
            if not options:
                buckets['none'][0] += 1
                continue
            signal = max(options, key=abs)
            key = 'positive' if signal > 0 else 'negative'
            buckets[key][0] += 1
            buckets[key][1] += int(bool(game['result']))
    rates = {key: (round(100 * wins / n, 1) if n else None, n)
             for key, (n, wins) in buckets.items()}
    pos, pos_n = rates['positive']
    neg, neg_n = rates['negative']
    gain = round(pos - neg, 1) if pos is not None and neg is not None else None
    return {
        'trainSignals': len(signals),
        'testDecisions': sum(n for n, _ in buckets.values()),
        'positive': {'winRate': pos, 'decisions': pos_n},
        'negative': {'winRate': neg, 'decisions': neg_n},
        'unseen': {'decisions': rates['none'][1]},
        'gainPP': gain,
        'generalizes': bool(gain is not None and gain >= 3 and
                            pos_n >= 30 and neg_n >= 30),
        'note': '时间外描述性检验；同局多英雄决策相关，不是因果克制验证。',
    }


def optimize_lineup(coefficients, *, banned=(), unavailable=(), lanes=None,
                    node_limit=5000, synergies=None, counters=None,
                    scenarios=None, scenario_upper=100.0,
                    scenario_overlap_penalty=10.0):
    """解出五路最优阵容；coefficients 可为 hero->数值 或 hero->系数明细。

    synergies 为 ``pair_synergies`` 的输出时，加入 y = x_i·x_j 的线性化约束；
    只有 x 变量参与分支，y 由整数 x 自动确定。scenarios（``opponent_scenarios``
    的输出）配合 counters 时，加入 v <= 每个对手场景下的得分，最大化 v，
    即对有限历史对手阵容做鲁棒 maximin（不是完整博弈树）。
    """
    lanes = tuple(lanes or LANES)
    excluded = set(banned) | set(unavailable)
    pairs = [(hero, lane) for hero in coefficients if hero not in excluded
             for lane in lanes if lane in HERO_ARCHETYPES.get(hero, {})]
    empty = {'status': 'infeasible', 'objective': None, 'picks': [], 'nodes': 0,
             'variables': 0, 'constraints': 0,
             'notes': ['没有可用的英雄-位置组合，无法排出阵容。']}
    if not pairs:
        return empty

    index = {pair: i for i, pair in enumerate(pairs)}
    weight = []
    for hero, _ in pairs:
        value = coefficients[hero]
        weight.append(float(value['coefficient'] if isinstance(value, dict) else value))

    rows = []
    for lane in lanes:
        coeffs = {index[(hero, lane)]: 1.0 for hero, other in pairs if other == lane}
        if not coeffs:
            return {**empty, 'variables': len(pairs),
                    'notes': [f'位置 {lane} 没有任何可用英雄。']}
        rows.append((coeffs, '=', 1.0))
    by_hero = defaultdict(list)
    for (hero, _), i in index.items():
        by_hero[hero].append(i)
    for ids in by_hero.values():
        if len(ids) > 1:
            rows.append(({i: 1.0 for i in ids}, '<=', 1.0))

    integral = [True] * len(weight)
    used = []
    for (a, b), row in sorted((synergies or {}).items()):
        if a in excluded or b in excluded or a not in by_hero or b not in by_hero:
            continue
        value = float(row['synergy'] if isinstance(row, dict) else row)
        if abs(value) < 1e-9:
            continue
        y = len(weight)
        weight.append(value)
        integral.append(False)                         # y 保持连续
        used.append({'heroes': [a, b], 'synergy': round(value, 4),
                     'games': row.get('games') if isinstance(row, dict) else None,
                     'index': y})
        own_a = {i: 1.0 for i in by_hero[a]}
        own_b = {i: 1.0 for i in by_hero[b]}
        # y <= x_a, y <= x_b, y >= x_a + x_b - 1
        rows.append(({**{i: -1.0 for i in own_a}, y: 1.0}, '<=', 0.0))
        rows.append(({**{i: -1.0 for i in own_b}, y: 1.0}, '<=', 0.0))
        combined = defaultdict(float)
        for i in own_a:
            combined[i] += 1.0
        for i in own_b:
            combined[i] += 1.0
        combined[y] = -1.0
        rows.append((dict(combined), '<=', 1.0))

    base = {}
    for hero, value in coefficients.items():
        base[hero] = float(value['coefficient'] if isinstance(value, dict) else value)
    counter_map = {}
    for (mine, enemy), row in (counters or {}).items():
        value = float(row['counter'] if isinstance(row, dict) else row)
        if abs(value) > 1e-12:
            counter_map[(mine, enemy)] = value

    objective = list(weight)
    upper = [1.0] * len(weight)
    scenarios_used = []
    if scenarios:
        v = len(weight)
        weight.append(0.0)
        integral.append(False)                          # 鲁棒目标 v 连续
        upper.append(scenario_upper)
        objective = [0.0] * v + [1.0]                   # 最大化最坏场景得分
        for scenario in scenarios:
            foes = set(scenario['heroes'] if isinstance(scenario, dict) else scenario)
            if not foes:
                continue
            row = {v: 1.0}
            for (hero, lane), i in index.items():
                penalty = sum(counter_map.get((hero, foe), 0.0) for foe in foes)
                # 与敌方场景重叠在该场景下不可用：用大惩罚代替全局排除，
                # 避免「所有场景出现过的英雄都不能选」这种过度保守的约束。
                if hero in foes:
                    penalty += -scenario_overlap_penalty
                row[i] = -(base[hero] + penalty)
            for syn in used:
                row[syn['index']] = -syn['synergy']
            rows.append((row, '<=', 0.0))
            scenarios_used.append({'heroes': sorted(foes),
                                   'games': scenario.get('games') if isinstance(scenario, dict) else None})

    solution = solve_binary(objective, rows, len(weight), node_limit=node_limit,
                            integral=integral, upper=upper)
    picks = []
    if solution['x'] is not None:
        for (hero, lane), i in index.items():
            if solution['x'][i] > 0.5:
                picks.append({'lane': lane, 'hero': hero,
                              'coefficient': round(weight[i], 4)})
    picks.sort(key=lambda row: lanes.index(row['lane']))
    heroes = {row['hero'] for row in picks}
    selected = [{'heroes': row['heroes'], 'synergy': row['synergy'],
                 'games': row['games']}
                for row in used
                if solution['x'] is not None and solution['x'][row['index']] > 0.5
                and set(row['heroes']) <= heroes]
    scenario_scores = []
    for scenario in (scenarios_used if solution['x'] is not None else []):
        foes = set(scenario['heroes'])
        score = sum(base[hero] for hero in heroes)
        score += sum(syn['synergy'] for syn in selected)
        score += sum(counter_map.get((hero, foe), 0.0)
                     for hero in heroes for foe in foes)
        score -= scenario_overlap_penalty * len(heroes & foes)
        scenario_scores.append(round(score, 4))
    notes = ['系数是描述性统计，不是因果强度；样本不足时用先验胜率收缩。']
    if used:
        notes += [
            f'P1：加入 {len(used)} 对稀疏配合项 y=x_i·x_j（线性化），只保留高样本强信号。',
            '配合信号是「同队共选胜率 - 个体胜率基线」，不是因果协同。',
            'LP 松弛可能给出分数解，分支定界只对整数 x 分叉；y 由 x 唯一确定。',
        ]
    if scenarios_used:
        notes += [
            f'P2：对 {len(scenarios_used)} 个历史对手阵容做鲁棒 maximin（v ≤ 各场景得分），不是完整博弈树。',
            f'与某场景敌方英雄重叠时按 {scenario_overlap_penalty} 分惩罚该场景，不做全局禁用。',
            '克制系数是「同队对位胜率 - 个体基线」的描述性信号，不是因果克制。',
        ]
    if not used and not scenarios_used:
        notes.append('P0 线性基线：仅单体系数 + 每路一人 + 禁用排除；不含配合、克制与对手响应。')
    return {
        'status': solution['status'],
        'objective': round(solution['value'], 4) if solution['value'] is not None else None,
        'picks': picks,
        'nodes': solution['nodes'],
        'variables': len(pairs),
        'synergyVariables': len(used),
        'scenarioCount': len(scenarios_used),
        'constraints': len(rows),
        'lpBound': round(solution['rootBound'], 4) if solution['rootBound'] is not None else None,
        'worstCaseScore': min(scenario_scores) if scenario_scores else None,
        'averageScenarioScore': (round(sum(scenario_scores) / len(scenario_scores), 4)
                                 if scenario_scores else None),
        'synergiesUsed': selected,
        'scenarios': scenarios_used[:10],
        'notes': notes,
    }
