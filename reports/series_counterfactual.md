# 系列赛反事实 A/B：greedy vs 系列感知（v0 结果：平局 + 仪器盲区）

> 管线：`scripts/series_counterfactual.py`——9 场 11 月 BO5/BO7 的阵容配置，
> 双策略在 `SeriesState` 里打完整系列赛（自动选边、fearless 池、盲选 G7），
> `OutcomeSimulator`（outcome_ensemble_full）逐局定胜负。
> aware = greedy + 跨局 denial ban（对手已用 +0.3/赢过 +0.45）+ 剩余舒适池
> pick（+0.3×(最高熟练度−均值)×10）。

## 结果（192 场模拟系列赛，12 seeds × 2 侧 × 8 场可用比赛）

| 指标 | 值 |
|---|---:|
| aware 系列赛胜率 | **50.0%** |
| 95% CI | [43.2%, 57.3%] |
| 平均局数 | 5.68 |

**在当前模拟器下，系列感知策略没有任何可测优势。**

## 为什么平局：评估仪器的结构性盲区

`OutcomeSimulator` 从**阵容组合**预测胜负——它的特征空间里没有：

1. **选手舒适度**：aware 的 pick boost 改变的是"谁来用这个英雄"，而模拟器
   只看五个英雄的组合，不看是谁在用——comfort 的效果对仪器不可见；
2. **系列赛上下文**：denial ban 的价值是"剥夺对手后续选项"，但模拟器评估的
   是当局组合——对手失去未来选项这件事，仪器无法计入。

所以这个 A/B 只能检测"组合质量"差异，而两个 boost 恰好都在组合质量之外。
这不是"系列感知没用"的证据，是**当前仪器看不到它在做的事**。

## 路径 (b) 的真实门槛

要回答"系列感知能否超过教练"，需要一把能看见comfort/系列状态的尺子：

- **下一件（需要新模型训练）**：outcome 模型加入选手×英雄熟练度特征
  （player_pool 已有）与系列赛上下文，重训 `OutcomeEnsemble` → 模拟器升级
  → 重跑本 A/B。数据都在仓库里（`prematch_games_raw.jsonl` 有逐局选手）；
- 或者：接受"仪器不可见"，把路径 (b) 收敛为**教练盲评**工具（像 wuce 盲测
  那样用人类裁判），绕开模拟器。

## 与全局的连接

至此路径 (b) 的三个部件状态：审计（denial 2.55×，教练在做）→ 规则注入
（模仿教练：负结果）→ 反事实 A/B（本报告：仪器盲区，平局）。链条完整地
说明：**系列赛的剩余价值卡在"没有 comfort-aware 的胜负模型"上**——
这又是一个数据/模型训练问题，不是规则问题。

复现：`python scripts/series_counterfactual.py --history <archive> --seeds 12`

## comfort-aware 模拟器：消融（2026-11-13）

把 as-of-date 选手×英雄熟练度（`build_comfort_features.py`，9,626 场，6 特征：
蓝/红方 [均值/最大/最小 mastery]）加进 OutcomeEnsemble 重训，同一 80/20 系列
切分对照：

| 变体 | log loss | AUC |
|---|---:|---:|
| base（组合 one-hot + elo + 系列比分） | 0.6717 | 0.6084 |
| + comfort（6 特征） | 0.6707 | 0.6081 |

**comfort 特征对单局胜负预测没有增益**（Δlog loss −0.001，AUC 持平）。
组合 one-hot + Elo 已经携带了舒适度标量能提供的全部信号。

这同时回溯解释了 A/B 平局：模拟器不是"看不见"一个真实存在的效果——
**这个效果在数据里就不存在**（至少不在"历史使用份额"这个形态里）。
与 v24 selector 的选手特征消融（no-player 只掉 0.4pp）、v21 的选手特征
结论一致：**选手层面信号在 KPL 观测数据里始终是边际的**。

产物：`data/models/outcome_ensemble_comfort.joblib`（spec n_comfort=6）、
`reports/outcome_comfort_metrics.json`、`scripts/build_comfort_features.py`、
`scripts/train_outcome_comfort.py`。重跑 A/B 已无意义（模拟器增益为零），
"comfort-aware 模拟器"分支以此关闭。

## 路径 (b) 的最终状态

三环全部闭合且指向同一结论：
1. 教练有系列赛行为（denial 2.55×）；
2. 该行为可被 base 模型吸收，规则注入无增益；
3. 违背它的"剩余池管理"在胜负上测不出优势——因为选手维度在单局胜负里
   本来就几乎没有信号。

**"超过教练"在现有可观测数据上的两条剩余路线**：(i) 教练盲评工具（人类
裁判，绕开模拟器）；(ii) 教练私有数据接入（路径 a）。除此之外的所有
数据内杠杆均已实测关闭。
