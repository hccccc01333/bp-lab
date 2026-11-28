# 六层 BP 决策栈：架构映射与实现说明

本文件把需求中的六层架构映射到本仓库的真实代码，并说明本次补齐的缺口。
**所有价值输出都是代理结构分差，不是胜率预测**（见 README 开头的表述边界、
`value_credibility_protocol.md` 的实验 A NO-GO 结论）。

## 层 → 代码映射

| 层 | 能力 | 已有资产 | 本次补齐 |
|---|---|---|---|
| 1 结构化知识层 | 英雄技能、协同克制、版本、选手英雄池、战队行为 | `data/kb/*`（技能/能力/官方关系/设计意图卡）、`versioning/`、`data/processed/hero_version_changes.parquet`、`camp_player_roles.parquet`、`games.parquet` | `src/kplbp/stack/knowledge.py`：`StructuredKnowledge` 统一 as-of 查询 API（技能/关系/版本事件/选手池/战队画像），支持依赖注入与缺失资产降级 |
| 2 局面价值模型 | 阵容优势、强势期、胜利条件 | `env/value.py`、`search/proxy_value.py`、`models/draft_value.py`、`env/series_value.py`（精确 BO DP） | `src/kplbp/stack/value.py`：`SituationValue.evaluate()` 输出分量、代理优势、early/mid/late 结构差与胜利条件卡片；显式 `caveat` |
| 3 对手策略模型 | 下一手预测、响应分布 | `rl/opponents.py`（单动作采样）、`selfplay.py`、`bench/algo_opponent.py`（仅实验） | `src/kplbp/rl/response_model.py`：`OpponentResponseModel.fit/predict/predict_next`，合法掩码内归一化分布；`DistributionOpponent` 可直接接入自博弈 |
| 4 BP 博弈搜索层 | 合法动作约束 + MCTS + 自博弈强化学习 | `env/draft.py`（合法掩码/fearless）、`rl/selfplay.py` + `ppo.py`（完整自博弈）、`bench/algo_search.py`（仅深度 1 实验） | `src/kplbp/search/mcts.py`：生产路径 PUCT 树搜索，所有扩展边来自 `legal_mask`，节点由 `clone()/apply()` 转移， rollout 使用对手响应分布；自博弈本身沿用既有实现 |
| 5 系列赛决策层 | BO3/BO5/BO7、已用英雄、比分、后续英雄资源 | `env/series.py`（比分/选边/G7 盲选）、`env/series_value.py` | `src/kplbp/stack/series.py`：`SeriesDecision.resources/plan`，输出跨局剩余英雄池、稀缺分路、赛点标记与逐手选项 |
| 6 决策解释与回测 | 推荐理由、备选路径、对手反制、策略对比 | `explain.py`（单通道理由）、`bench/runner.py`（单手决策 benchmark） | `src/kplbp/stack/explain.py`：`DecisionExplainer`（四类产物）+ `Backtester`（逐决策回放与策略对比） |

统一入口：`src/kplbp/stack/pipeline.py` 的 `KPLBPStack.build()/recommend()/plan_series()/backtest()`。

## 最小用法

```python
from kplbp.env.draft import DraftState, HeroTable
from kplbp.search.mcts import MCTSConfig
from kplbp.stack import KPLBPStack

stack = KPLBPStack.build(hero_table, mcts_config=MCTSConfig(simulations=32))
rec = stack.recommend(DraftState(hero_table=hero_table), topk=3)
print(rec.hero_id, rec.explanation.reason, rec.explanation.opponent_counters)
```

`logged_decisions=[(action_type, step, hero_id), ...]` 可用历史决策拟合对手响应分布；
不传时退化为“可见 meta 先验 + 角色补位”的平滑分布。
所有构造器均接受显式路径/数据结构，测试无需加载完整档案。

## 边界与已知限制

1. 价值与搜索输出是**代理**；项目没有可信胜率模型，不得表述为“提高胜率”。
2. 对手分布是平滑条件频率 + 可见先验，不是均衡策略；官方关系条目是设计意图，
   不含实测效应值（`knowledge.py` 延续了 `empirical_effect_pp` 护栏）。
3. 选手池使用哈希 id 与 MM-DD 时间，`as_of` 只在采集窗口内过滤；战队行为来自
   `games.parquet` 的历史频率，不能外推到未来版本。
4. `MCTSSearch` 默认 32 次模拟、深度 6、每节点 top-12 分支；这是可复现的机制
   实现，不是“搜索带来收益”的证据（收益闸门此前未通过）。
5. 系列赛跨局规划当前给出资源视图与逐手选项，未实现完整跨局策略 DP；精确
   `series_win_prob` 需要外部给定每局 p，本栈不生成该 p。

## 验证

```bash
python -m pytest tests/test_stack.py -q
python -m pytest -q
```

测试覆盖：知识查询（技能/双口径关系/版本/选手/战队）、价值边界与 caveat、
响应分布归一化与合法掩码、MCTS 合法性与确定性、系列赛资源与赛点、
解释四产物、回测 top-1/top-3、端到端 `KPLBPStack`。
