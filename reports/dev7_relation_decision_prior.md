# dev7：深度关系决策先验能否改进 selector（结果）

> 预注册：[docs/dev7_relation_decision_prior_prereg.md](../docs/dev7_relation_decision_prior_prereg.md)
> （结果前写死）。机器结果：[dev7_relation_decision_prior.json](dev7_relation_decision_prior.json)。
> 知识库口径：[docs/hero_relation_decision_priors.md](../docs/hero_relation_decision_priors.md)。

## 1. 问题与判定

研究要求把 804 条官方关系 + 深度机制标注**当作决策知识**。
本报告只回答其中一个可测问题：它们能否作为**模型决策特征**带来 Top-3 增量。
预注册主对比 `mech − official`（24 维机制标签特征 vs v37 两列关系先验），
两相位各 4 seed，按大场聚类 bootstrap，Bonferroni 97.5% CI。

## 2. 结果（2026-10 干净留出，n=3300，41 个大场）

| 相位 | official Top-3 | mech Top-3 | mech − official（点估计） | 97.5% CI | official − control（复现核对） |
|---|---:|---:|---:|---:|---:|
| ban | 0.5291 | 0.5255 | **−0.36pp** | [−1.89, +1.21] | −0.06pp（v37 一致） |
| pick | 0.4788 | 0.4727 | **−0.61pp** | [−1.40, +0.18] | +0.61pp（v37 一致） |

v37 的两列关系先验本身复现了历史结果（ban −0.06pp、pick +0.61pp），
说明本轮管线与历史可比。

## 3. 按预注册判据的结论

- 阳性？**否**。两相位点估计都为负，CI 均跨 0。
- 确定性负结果（两相位 CI 上界 < +0.50pp）？**未达到**：
  pick 上界 +0.18pp 满足，但 ban 上界 +1.21pp 不满足。
- 因此按预注册写**有界结论**：
  - ban：机制标签相对 v37 的 Top-3 增益可排除 **> +1.21pp**；
  - pick：可排除 **> +0.18pp**。
  - 观测到的点估计 −0.36pp / −0.61pp 进一步提示没有可用增益，但不再换词表、
    换维度或换留出集去找正结果。

## 4. 这否定「决策知识」吗？**不**

预注册第 6 节已写明：本实验只测模型动作预测增量，不决定它作为人类决策知识的合法性。
结论应读作：

- **人类决策侧**：这 804 条仍然是合法的设计意图决策先验——
  机制链、触发条件、失效边界是教练判断「当前局面要不要考虑这对关系」的依据。
- **模型特征侧**：在现有 selector 架构、wide 候选池、2026-10 留出上，
  24 维机制标签**没有可测的 Top-3 增益**；不应接入模型决策链路。
- 这与 v37 的原始关系零结果方向一致：设计意图关系在这套动作预测任务上
  不是可用的增量特征，不等于它在 BP 决策语境里没有知识价值。

## 5. 边界与复现

- 标签来自 2026-11-18 官网快照，非结果统计；时间序列正式使用仍需 as-of 对齐。
- 所有 `empirical_effect_pp` 仍为 null；Top-3 命中变化不是胜率变化。
- 复现：`python -I scripts/dev7_relation_decision_prior.py`
  （脚本在开始训练前会创建空 `reports/pr1_review/empty_raw_games.jsonl`，
  只为让 `load_splits` 通过，不改动已有特征缓存）。
