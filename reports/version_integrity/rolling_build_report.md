# 滚动数据集构建报告 / Rolling Build Report

- 状态：`unchanged`；**dataset_quality = `degraded`**
- gate：**PASS**
- 降级告警（可发布供诊断、禁主结论）：无
- as_of：`2024-02-01`，lag_days=`1`
- data_version（输入+代码触发键）：`1f97f656fe9264c41df2acd026cb38806e84c0387e58ca4efbe63eca22ec0a65`
- 上一个已发布 data_version：`1f97f656fe9264c41df2acd026cb38806e84c0387e58ca4efbe63eca22ec0a65`
- table_data_version（派生表内容身份）：`(未生成)`
- data_version 变化：否
- 新增事件：0；新增 revision：0
- golden 行数：0
- 模拟流程降级：**False**
- manifest verify_manifest：**FAIL**
- manifest 关键字段：`base_lag_days=0`、`feature_watermark_min_lag_days=2`、`enactment_buffer_days=0`、`dataset_quality=degraded`。

## 本次增量摘要

新数据只追加（append-only），不删除旧比赛、不改写历史 manifest。旧 manifest 归档路径：`(本次无归档)`。
回退路径（gate 硬阻断时下游继续使用的已发布版本）：`1f97f656fe9264c41df2acd026cb38806e84c0387e58ca4efbe63eca22ec0a65`。

## gate 语义（契约 v1.2）

1. **硬 BLOCK**：`feature_watermark >= as_of_ts - lag_days`、schema 校验失败、revision 歧义、quarantined 英雄混入候选池、data_version 不匹配。
2. **允许发布供诊断**：`first_seen_unverified` / `dataset_quality=degraded`。unknown 英雄默认保留候选池，不伪造排除；`exclude_unverified=True` 只做敏感性分析变体（单独产物、单独报告）。审计项 0 BLOCKED 不硬阻断，否则流水线彻底停摆。degraded 数据禁止产生主结论。
3. `proxy_first_use_date`（games 最早出现日期）只是**上界**，禁止当上线日期；仅用于生成疑似未来英雄清单。
4. BLOCK 时保持旧 manifest 与 `published/data_version` 不变。

## 数据版本语义

- `data_version` 变化 = 输入快照或代码变化，**需要重建**（幂等触发键）。
- `table_data_version` 变化 = 派生表产物内容变化，证明产物未被改写。
- 两者同时写入 manifest 与实验结果；golden 每行 `data_version` 与主字段一致。

## BP 规则版本（eras）

逐局按 `ban_count` / `first_pick_team1` / `last_pick_team1` / `blue_has_first_pick` / `bo` / `game_index` / `series_score_*` 驱动DraftState 参数与 `rule_version`，不写死 5-ban / 当前 KPL 序列。

| rule_version | 决策行数 |
|---|---:|
| (本次无可用样本) | 0 |

- 无法用现有序列模板表达的规则组合：**N/A 局**（标记 `rule_version_unsupported`，跳过而非套默认规则）。
- 现有模板：4-ban / 5-ban（blue-first 与 red-first 均已处理）；0-ban、3-ban 局属于无法表达的历史规则，保留在 games.parquet 且逐局标记。

## golden dataset 自检

- gate：`N/A`；dataset_quality：`N/A`
- 泄漏行数：N/A；无历史跳过的比赛：N/A；quarantined 命中行数：0；疑似未来英雄行数（proxy 上界口径）：0，累计疑似槽位：0；上线日期与比赛冲突行数：0（冲突英雄 0 个，不排除、仅标记）
- 上线日期源状态：`{}`

### 候选池污染规模（实测，proxy 上界口径，仅诊断）

以 `proxy_first_use_date`（仅上界、不是上线日期）估计：9,857 局中 **9,692 局（98.3%）**候选池含至少 1 个疑似未来英雄；平均每局 **20.08** 个；2020 年平均 **46.32** 个、最多 **86** 个。逐年均值：2020: 46.32 / 2021: 30.60 / 2022: 25.17 / 2023: 20.00 / 2024: 13.11 / 2025: 7.94 / 2026: 3.03。

结论：候选池污染几乎覆盖全部历史，只能靠 degraded 标记 + 敏感性分析处理，**不能靠删除比赛**；历史数据一律保留。
