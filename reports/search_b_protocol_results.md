# 实验 B 结果（探索性；不覆盖实验 A 的 NO-GO）

> 协议：[docs/search_experiments_protocol.md](../docs/search_experiments_protocol.md)。决策点 32 个，搜索深度 4 手，每决策仅 1 次 selector 调用。

## 1. 机械可行性

- 合法动作率：**100.0%**（低于 100% 即实验失败）；
- 教练动作落在 selector Top-8 内：**78.1%**（候选覆盖，不是质量）；

## 2. 教练一致性（仅描述，不作结论）

| 算法 | Top-1 命中历史教练动作 |
|---|--:|
| greedy | 25.00% |
| beam | 28.12% |
| puct | 18.75% |

## 3. 跨评分器评判（V_AUDIT，防止自证）

| 算法 | V_AUDIT 叶子分（均值） |
|---|--:|
| greedy | +0.0563 |
| beam | +0.0519 |
| puct | +0.0509 |

## 4. 稳定性

- 切换对手模型（bc → binding）后 PUCT 首选不变比例：**100.0%**；
- V_SEARCH 权重 ±20% 扰动 20 次后 PUCT 首选不变比例：**27.2%**。

稳定性低说明结果对代理价值/对手模型敏感——在实验 A 已判定价值不可信的前提下，这比任何分数排名都更值得报告。

## 5. 边界

- 本实验**不宣称**搜索优于教练或胜率提升；所有分数都是规则代理（V_SEARCH / V_AUDIT）；
- 决策点来自 `games.parquet` 的逐方 Ban/Pick 集合，按 KPL 模板填入 20 手；同队连选块内的真实顺序在归档里不可辨识（见 [docs/bp_series_framework.md](../docs/bp_series_framework.md) §1.3），因此前缀是合法重构而非逐手真值——这只影响状态真实性，不影响搜索机制结论；
- 部署权重与 `draft_server.py` 未改动；
- 与实验 A 冲突时以 A 为准（见 [reports/value_credibility_a.md](value_credibility_a.md)）。
