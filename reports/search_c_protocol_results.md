# 实验 C 结果（探索性；不覆盖实验 A 的 NO-GO）

> 协议：[docs/search_experiments_protocol.md](../docs/search_experiments_protocol.md)。30 个 BO5/BO7 大场 × 6 条件（2 对手风格 × 3 资源权重），共 180 条条件记录。赛果由 ConstantSimulator(blue_edge=0) 采样，**不是结果指标**。

## 1. 代理收益（V_AUDIT，按比分 DP 加权）

- aware − greedy 代理分：**+0.0085**，大场级 bootstrap 95% CI [-0.0017, +0.0188]；
- 辅助指标代理系列赛价值：greedy 0.5105 vs aware 0.5124；

| 条件（对手风格｜资源权重） | aware − greedy 代理分 |
|---|--:|
| meta|0.0 | +0.0134 |
| meta|0.5 | +0.0037 |
| meta|1.0 | -0.0042 |
| counter|0.0 | +0.0219 |
| counter|0.5 | +0.0121 |
| counter|1.0 | +0.0043 |

## 2. 资源一致性与教练偏离

- 后期局（第 3 局起）高价值英雄数 aware − greedy：**-0.008**；
- 与历史教练阵容的 Jaccard：greedy 0.0520，aware 0.0273（仅描述）。注意：ConstantSimulator 的赛果与历史不同，模拟系列赛的比分与局数会偏离真实进程，因此按局号对齐的 Jaccard 天然很低，**不能解释为与教练分歧**。

## 3. 稳定性

- V_SEARCH 权重 ±20% 扰动 10 次后 aware/greedy 代理分排序不变比例：**81.0%**。

## 4. 边界

- 所有数字都是**代理分 / 代理系列赛价值，非真实胜率**；
- 不宣称系列感知优于教练，不宣称胜率提升；
- 部署权重与 serve 脚本未改动；与实验 A 冲突时以 A 为准（[reports/value_credibility_a.md](value_credibility_a.md)）。
