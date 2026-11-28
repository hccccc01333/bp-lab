"""选人优化原型：能力系数 + 收缩胜率 [+ 稀疏配合] → 整数规划 → 五路阵容。

用法（在项目根目录）：
    .venv_llm\\Scripts\\python.exe scripts/run_optimizer.py --bans 镜 澜
    .venv_llm\\Scripts\\python.exe scripts/run_optimizer.py --synergy --out result.json
    .venv_llm\\Scripts\\python.exe scripts/run_optimizer.py --robust --validate

默认 P0 线性基线；--synergy 开启 P1 配合项；--robust 开启 P2 历史对手
场景 + 克制项的鲁棒 maximin；--validate 按日期切分做时间外检验。
数据源：data/processed/games.parquet（本仓库自己的 KPL 对局表）。
胜率 / 配合 / 克制都是描述性统计，不是因果强度；P2 不是完整博弈树。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from kplbp.optimizer import (counter_signals, hero_coefficients, load_games,  # noqa: E402
                             optimize_lineup, opponent_scenarios, pair_synergies,
                             validate_counter_signals)


def main(argv=None):
    ap = argparse.ArgumentParser(description='0-1 整数规划选人（P0 基线 / P1 配合）')
    ap.add_argument('--games', default=None, help='对局表，默认 data/processed/games.parquet')
    ap.add_argument('--source', default='kpl', help='胜率只在同一数据源内统计（kpl/scrim/空串=全部）')
    ap.add_argument('--bans', nargs='*', default=[], help='本局已禁用 / 不可用的英雄')
    ap.add_argument('--cap-weight', type=float, default=0.5, help='能力标签权重')
    ap.add_argument('--win-weight', type=float, default=0.5, help='收缩胜率权重')
    ap.add_argument('--prior-games', type=float, default=20, help='胜率收缩的先验场次')
    ap.add_argument('--top', type=int, default=10, help='打印系数最高的英雄数')
    ap.add_argument('--synergy', action='store_true', help='开启 P1：加入双人配合项')
    ap.add_argument('--min-pair-games', type=int, default=30, help='配合项最少同队场次')
    ap.add_argument('--max-pairs', type=int, default=80, help='只保留信号最强的若干对')
    ap.add_argument('--synergy-weight', type=float, default=1.0, help='配合项权重')
    ap.add_argument('--prior-pair-games', type=float, default=8, help='配合胜率收缩的先验场次')
    ap.add_argument('--robust', action='store_true', help='开启 P2：历史对手场景 + 克制项鲁棒 maximin')
    ap.add_argument('--min-counter-games', type=int, default=30, help='克制项最少对位场次')
    ap.add_argument('--max-counter-pairs', type=int, default=60, help='只保留信号最强的若干对位')
    ap.add_argument('--counter-weight', type=float, default=1.0, help='克制项权重')
    ap.add_argument('--prior-counter-games', type=float, default=8, help='克制胜率收缩的先验场次')
    ap.add_argument('--scenarios', type=int, default=30, help='鲁棒优化的历史对手阵容数')
    ap.add_argument('--min-scenario-games', type=int, default=3, help='对手阵容最低出现次数')
    ap.add_argument('--validate', action='store_true', help='按日期切分，时间外检验克制信号')
    ap.add_argument('--out', default=None, help='可选：把完整结果写入 JSON 文件')
    args = ap.parse_args(argv)

    games = load_games(args.games)
    coefficients = hero_coefficients(
        games, source=args.source or None,
        capability_weight=args.cap_weight, win_weight=args.win_weight,
        prior_games=args.prior_games)
    synergies = pair_synergies(
        games, coefficients, source=args.source or None,
        min_games=args.min_pair_games, prior_games=args.prior_pair_games,
        synergy_weight=args.synergy_weight, max_pairs=args.max_pairs,
    ) if args.synergy else {}
    source = args.source or None
    counters = counter_signals(
        games, coefficients, source=source,
        min_games=args.min_counter_games, prior_games=args.prior_counter_games,
        counter_weight=args.counter_weight, max_pairs=args.max_counter_pairs,
    ) if args.robust else {}
    scenarios = opponent_scenarios(
        games, source=source, min_games=args.min_scenario_games,
        max_scenarios=args.scenarios, banned=args.bans,
    ) if args.robust else []
    lineup = optimize_lineup(coefficients, banned=args.bans, synergies=synergies,
                             counters=counters, scenarios=scenarios)
    ranking = sorted(coefficients.items(), key=lambda kv: -kv[1]['coefficient'])[:args.top]
    validation = None
    if args.validate:
        rows = sorted([g for g in games if not source or g.get('source') == source],
                      key=lambda g: (g.get('date') or '', g.get('id', '')))
        days = sorted({g.get('date') for g in rows if g.get('date')})
        if len(days) >= 4:
            split = days[max(1, int(len(days) * .7))]
            train = [g for g in rows if g['date'] < split]
            test = [g for g in rows if g['date'] >= split]
            if len(train) >= 10 and len(test) >= 4:
                validation = validate_counter_signals(
                    train, test, source=source,
                    min_games=args.min_counter_games,
                    prior_games=args.prior_counter_games)
        if validation is None:
            validation = {'status': 'insufficient',
                          'reason': '数据日期或可用比赛不足，无法做时间外检验。'}
    payload = {
        'model': ('P2-robust' if args.robust else
                  'P1-synergy' if args.synergy else 'P0-linear'),
        'dataSource': args.source or 'all',
        'games': len(games),
        'heroes': len(coefficients),
        'bans': args.bans,
        'weights': {'capability': args.cap_weight, 'win': args.win_weight,
                    'priorGames': args.prior_games,
                    'synergy': args.synergy_weight if args.synergy else 0.0,
                    'counter': args.counter_weight if args.robust else 0.0},
        'lineup': lineup,
        'validation': validation,
        'topCoefficients': [{'hero': hero, **row} for hero, row in ranking],
        'topSynergies': [{'heroes': list(pair), **row}
                         for pair, row in sorted(
                             synergies.items(), key=lambda kv: -abs(kv[1]['signal']))[:args.top]],
        'topCounters': [{'mineFoe': list(pair), **row}
                        for pair, row in sorted(
                            counters.items(), key=lambda kv: -abs(kv[1]['signal']))[:args.top]],
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding='utf-8')
        print(f'结果已写入 {args.out}')
    else:
        sys.stdout.reconfigure(encoding='utf-8')
        print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
