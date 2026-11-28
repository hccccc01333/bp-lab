# 实验登记表模板（Experiment Registry Template）

> 版本：2026-11-21（v1）
> 配套协议：`docs/rolling_eval_protocol.md`
> 适用：A/B/C/D 四组对照、Benchmark F（跨版本泛化）、Benchmark G（英雄机制/组合协同适应）、所有 lag 安慰剂与复验。
> 纪律：**一次运行一行，追加不覆盖**。字段缺失一律标 `degraded`，`degraded` 实验禁止作为主结论、禁止进论文主表。

---

## 0. 填写纪律（先读）

1. **数据集质量分级**（`dataset_quality`，见协议 §2.3）：
   - `certified` 需六项全满足：① `data_version` 逐行一致且 `table_data_version` 经 `verify_manifest` 校验；② `feature_watermark <= as_of_date`（91m 快照 ≥2 天）；③ `base_lag_days` 与绝对 `lag_days` 显式登记；④ `enactment_buffer_days` 独立登记且置信度 ≥0.5；⑤ `first_seen_status='known'`（独立源白名单 + 置信度 ≥0.5）；⑥ Version Integrity Audit（6 项 0–5）无 `blocked`/`fail`。
   - **当前实际状态 = `degraded` / `not_certified`**：池内 133 英雄的独立上线日期 known
     **127/133（95.5%）**、unknown 6、quarantined 0，审计项 0 已 `pass`；项 2/3/5 为
     `warn`，项 1（赛事版本映射）仍 `blocked`。certified gate **2/4**，当前不存在 certified 数据集。
   - `dataset_status`（产物完整性 golden/degraded）与 `dataset_quality`（可信度 certified/degraded）是两个维度；当前两者均为 degraded。
   - **使用边界**：`degraded` 只允许 **A/B 诊断与敏感性分析**；**禁止产生主结论**（C/D、F/G、论文主表）。若只能在 degraded 上跑，必须标注"**探索性 / 不可进主表**"。
   - 三态：`known` 独立源确认；`unknown` 无独立源但比赛中有使用记录（**默认保留在候选池，`exclude_unverified=False`，不得伪造排除**）；`quarantined` 证据冲突（排除）。`proxy_first_use_date` 仅上界，只审计不硬排除。
   - **certified 量化门槛（已锁定，共 4 项）**：① `first_seen_status='known'` 且
     `first_seen_confidence ≥ 0.5` 的英雄占比 ≥95%（**pass**，127/133）；② test 2026-10
     =87/87、mechanism_break=132/132、forward 2026-11 ≥90%（**fail**，82/87、125/132、
     119/124）；③ 审计项 0 转 pass（**pass**）；④ 审计项 1–5 无 blocked/fail（**fail**，
     item1=blocked）。合计 **2/4，verdict=`not_certified`**；不达标则维持 degraded，仅探索性、禁入主表。
   > `enactment_buffer_confidence < 0.5` 的行进 `low_confidence_buffer.csv`，只用于敏感性分析、不得进主表。
2. **不同 `data_version` 的结果禁止直接比较**；跨版本比较必须先对齐 `data_version` 并写明差异。
3. **`contract_version`**（当前 `1.2`）必须与 `build_manifest.json` / `audit.json` 一致。
4. 指标 CI 主口径为**系列赛聚类 bootstrap**（B=1000~5000），必须写 `[下界, 上界]`；小样本（n<30 系列赛）只写点估计 + n，标注"描述性"。
5. 所有被冻结的历史结果 `status = STALLED`，保留原数字、不删除、不宣布失效。
6. **规则版本约束（schema 强制）**：`ban_count ∈ {0,3,4,5}`；0/3-ban 局无可验证模板，须标 `rule_version='rule_version_unsupported'`、`sequence_template='unsupported'` 并**跳过规则套用**；禁止继承默认 4/5-ban 规则（规则穿越）。此类决策单列、不进规则合法性分母。导出常量 `BP_RULE_UNSUPPORTED`、`UNSUPPORTED_BAN_COUNTS=(0,3)`、`SUPPORTED_SEQUENCE_TEMPLATES`。

---

## 1. 字段字典（所有表通用）

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `experiment_id` | str | ✅ | 唯一，`YYYYMMDD_HHMM_短描述` |
| `run_at` | ISO8601 | ✅ | 运行时间 |
| `data_version` | sha256(64) | ✅ | 触发/输入版本（输入快照 + 代码 hash），来自 `build_manifest.json`，且等于 `bp_decision_asof.data_version`；变化代表输入或代码变化需重建 |
| `table_data_version` | sha256(64) | ✅ | 派生表产物内容版本 `schema.compute_data_version(tables)`，供 `verify_manifest` 校验；变化代表派生表内容变化。**必须与 data_version 分开记录** |
| `contract_version` | str | ✅ | 当前 `1.2` |
| `feature_watermark` | date | ✅ | 最新特征时间戳；必须 ≤ as_of_date；91m 快照 ≥2 天 |
| `base_lag_days` | int | ✅ | 主配置 revision lag，裁决为 **0**（事实生效日语义） |
| `lag_days` | int | ✅ | 绝对档位 = base + {0,1,3,7}；安慰剂档位单独跑，禁止写"默认" |
| `enactment_buffer_days` | int | ✅ | 公告日→赛场启用缓冲，默认 0，可选 1–7；**独立于 lag，不得混用** |
| `enactment_buffer_confidence` | float | ✅ | <0.5 标 low-confidence，进 `low_confidence_buffer.csv`，禁入主表 |
| `feature_watermark_min_lag_days` | int | 建议 | 91m 类特征水位下限，建议 2 |
| `independent_release_date_source` | bool | ✅ | 是否使用独立上线日期源（`first_seen_status='known'` 且白名单达标）；池内 127/133 已 known |
| `dataset_status` | golden\|degraded | ✅ | 产物完整性；见协议 §2.3 |
| `dataset_quality` | certified\|degraded | ✅ | 数据可信度；当前全部 degraded。**degraded 禁作主结论** |
| `ban_count` | int（0/3/4/5） | ✅ | 来自 games.parquet 的 ban era；0/3 为 unsupported |
| `sequence_template` | kpl\|ranked_5\|unsupported | ✅ | 序列模板；仅 `SUPPORTED_SEQUENCE_TEMPLATES` 合法 |
| `rule_version` | str | ✅ | 0/3-ban 局必须为 `BP_RULE_UNSUPPORTED`（`'rule_version_unsupported'`），跳过规则套用；**禁止继承默认 4/5-ban 规则（规则穿越）**，schema 强制 |
| `first_seen_status` | known\|unknown\|quarantined | ✅ | 池内 known=127、unknown=6、quarantined=0；unknown 默认保留，仅 quarantined 排除 |
| `proxy_first_use_date` | date\|null | 建议 | 仅上界，用于"疑似未来英雄"审计，不硬排除、不进主表 |
| `git_commit` | str | ✅ | 代码与配置版本（含契约 schema.py / asof.py 版本） |
| `过滤档位` | T0_raw\|T1_asof\|T2_placebo_pass\|T3_clean | ✅ | 见协议 §2.4 |
| `n_decisions` | int | ✅ | 决策数 |
| `n_series` | int | ✅ | 系列赛数（聚类 bootstrap 单位） |
| `n_matched` / `n_full_valid` | int/int | B 组必填 | 相同样本 / 完整有效样本分母 |
| `Top-1 [95% CI]` | str | ✅ | 点估计 + 聚类 bootstrap CI |
| `Top-3 [95% CI]` | str | ✅ | 同上 |
| `NLL [95% CI]` | str | 有条件 | 输出概率时必填 |
| `ECE` | float | 有条件 | 同上 |
| `合法率` | float | ✅ | 必须为 1.0 或写明豁免 |
| `候选池覆盖率` | float | ✅ | 合法候选被模型打分比例 |
| `分层报告引用` | path | ✅ | 赛季/版本、phase、game_index、bo、side、时间子集 |
| `audit_ref` | path | ✅ | `reports/version_integrity/audit.json` + `audit.md`（对应 data_version） |
| `placebo_ref` | path | ✅ | `placebo_lag_{1,3,7}.json` + `placebo_summary.md` |
| `verdict` | ROBUST\|FRAGILE\|N/A | ✅ | lag 安慰剂判定：主结论在 +1/+3/+7 方向一致为 ROBUST；方向性翻转为 FRAGILE（禁入主表） |
| `status` | STALLED\|ACTIVE\|PROMISING\|REJECTED\|degraded | ✅ | 见协议 §0/§9 |
| `被复核的旧结论ID` | str（REV-xx） | 复核必填 | 对应协议 §9A 总表，如 `REV-01`；非复核实验填 N/A |
| `旧结果` | str | 复核必填 | 历史报告原数字，**保留不改写** |
| `新结果` | str（含 95% CI） | 复核必填 | golden dataset 重建特征后的重跑结果 |
| `判定` | 维持\|修正\|撤回\|已撤回 | 复核必填 | "撤回"须附 CI / lag 安慰剂 FRAGILE / 审计 FAIL 证据；"已撤回"为 leak_audit 终态，不重复处理 |
| `notes` | str | 建议 | 兼容策略、隔离英雄数、异常说明 |

---

## 2. 主登记表（A/B/C/D + F + G 通用，一行一实验）

| experiment_id | run_at | data_version | table_data_version | contract_version | feature_watermark | base_lag_days | lag_days | enactment_buffer_days | enactment_buffer_confidence | independent_release_date_source | dataset_status | dataset_quality | git_commit | 过滤档位 | n_decisions | n_series | Top-1 [CI] | Top-3 [CI] | NLL [CI] | 合法率 | 池覆盖率 | 分层引用 | audit_ref | placebo_ref | verdict | status | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `20261121_0300_A_stalled` | | `<历史版本>` | N/A | N/A | `<历史watermark>` | N/A | N/A | N/A | N/A | false | degraded | degraded | `<旧commit>` | T0_raw | 845 | — | — | 35.6%（纯 OOS 旧口径，待复验） | — | — | — | — | N/A | N/A | N/A | STALLED | 845 纯 OOS；1,203 集并列参考、不混算 |
| `20261121_0315_B_pad_mask` | | | | 1.2 | | | | | | | | degraded | | T2_placebo_pass | | | | | | | | | | | | | 兼容策略=pad-mask |
| `20261121_0330_C_forward` | | | | 1.2 | | | | | | | | degraded | | T3_clean | | | | | | | | | | | | ACTIVE* | 前向时间切分 §5；*degraded 禁主结论，须标探索性 |
| `20261121_0345_D_version` | | | | 1.2 | | | | | | | | degraded | | T3_clean | | | | | | | | | | | | ACTIVE* | 含版本特征；*同上 |
| `20261121_0400_F_boundary01` | | | | 1.2 | | | | | | | | degraded | | T3_clean | | | | | | | | | | | | | boundary_id=…；degraded → 探索性 |
| `20261121_0415_G_revpair` | | | | 1.2 | | | | | | | | degraded | | T3_clean | | | | | | | | | | | | | 表征=G2 revision_pair；degraded → 探索性 |

> 示例行仅为格式示意；实际填写时替换占位符。A 行保留历史数字作为 STALLED 记录。

---

## 3. A/B/C/D 专用附表（诊断与主结论分栏）

| experiment_id | 组 | 数据口径 | 状态/合法池 | 模型 | 重训 | 版本特征 | n_matched | n_full_valid | 相同样本 Top-3 [CI] | 完整有效样本 Top-3 [CI] | 结论角色 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| | A | 旧 T0_raw | 旧 | 冻结旧模型 | 否 | 无 | — | — | | | STALLED 历史参考 |
| | B | 修正 T2+ | 修正 | 冻结旧模型 | 否 | 无 | | | | | **诊断 ONLY**，A vs B 不得作主结论 |
| | C | 修正 T3 | 修正 | 新训练同族 | 是 | 无 | — | — | | | **主结论 1**（前向时间测试） |
| | D | 修正 T3 + 版本特征 | 修正 | 新模型 | 是 | 有 | — | — | | | **主结论 2**（前向时间测试） |

**B 组强制备注栏**（每行必填）：
- **兼容策略（已锁定）**：`pad-mask`——保持旧输入维度，新增候选 mask 为不可选、消失候选置零；**A/B 全程一致，不得中途更换**
- `remap` / `reject` 仅作敏感性变体，单独报告、不得进主表；若用 `remap`，跨 `mechanism_break` 映射必须标注"机制已变，映射仅为兼容非等价"；若用 `reject`，剔除决策仍留在 full-valid 分母
- 候选池是否变化：是 → 双报告两列必须都填；否 → 注明"池未变，双报告同值"

**主结论声明栏**（每组 C/D 至少一句）：
> 英雄池随版本变化（新英雄上线、重做、数值调整导致合法候选池与 strength 变化），因此 A vs B 的差值混合了"状态/合法池修正"与"候选池变化"，**只能诊断**；主结论必须由 C/D 的**前向时间测试**给出。

---

## 4. Benchmark F 登记表（跨版本泛化）

| experiment_id | boundary_id | change_class | mechanism_break | data_version | lag_days | 训练窗 | 测试窗 | 注入更新样本数 u | 基线 (no-update/full-retrain/recent_window_prior) | Drop_pp (pre−post) [CI] | Recovery(u) [CI] | u* (半恢复所需更新数) | verdict | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | | rework/mechanic/major_numeric/new_hero/bp_rule | true | | | 边界前≥60天 | 边界后按周 w1..w8 | 0/100/300/1000 | | | | | | |

> `minor_numeric`/`global_env` 作弱边界单列；`unknown` 不计边界但需在备注列出。每个 baseline 独立一行，禁止合并。

---

## 5. Benchmark G 登记表（版本感知的组合/协同表征）

> 组合特征键统一为 `revision_pair_key(A,B,row.revision_map)` = `"|".join(sorted([revA, revB]))`；任一侧缺失返回 None，不构造伪特征，记入 `unverified_first_seen.csv`。

| experiment_id | 表征ID | 表征名 | revision_pair 覆盖率 | unverified 英雄数 | 相同英雄空间 | 相同 split | 相同计算预算 | Top-3 [CI] | 相对 G1 的配对 Δ [CI] | Holm 校正后 p | verdict | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | G1 | 静态 hero 对 ID | N/A | | ✅ | ✅ | ✅ | | 控制组 | — | | |
| | G2 | **版本 pair embedding（revision_pair_key）** | | | ✅ | ✅ | ✅ | | | | | |
| | G3 | 动态技能特征（组合层） | | | ✅ | ✅ | ✅ | | | | | |
| | G4 | 机制图谱（英雄对关系） | | | ✅ | ✅ | ✅ | | | | | |
| | G5 | 持续学习 | | | ✅ | ✅ | ✅ | | | | | |

**G 组降级规则栏**（每行必填）：
- `first_seen_status=unknown` 的英雄：`asof_legal_pool(exclude_unverified=False)`（默认）→ **保留在候选池，不得伪造排除**；仅 `exclude_unverified=True` 的敏感性分析排除，单独报告、标 low-confidence、不得进主表；`quarantined` 始终排除；记入 `unverified_first_seen.csv` 只作审计。
- `proxy_first_use_date` 仅用于"疑似未来英雄"审计清单，**只审计不硬排除**；低置信度项标注 `low-confidence`，不得进主表；
- 跨 revision 池化统计：禁止（同一英雄对不同 revision 组合必须视为不同特征）。

---

## 6. lag 安慰剂与 FRAGILE/ROBUST 判定表

| experiment_id | base_lag_days | 绝对 lag_days (base+1/3/7) | enactment_buffer_days | feature_watermark | 主指标方向 (base) | 安慰剂方向 (+1/+3/+7) | 是否方向性翻转 | verdict | 落盘文件 |
|---|---|---|---|---|---|---|---|---|---|
| | 0 | 1/3/7 | | | | | 是 → FRAGILE / 否 → ROBUST | | `placebo_lag_{1,3,7}.json`, `placebo_summary.md` |

> 三参数分离（裁决）：revision `base_lag_days=0`；91m 类胜率快照由 `feature_watermark` 约束 ≥2 天（不复用 revision lag）；`enactment_buffer_days` 独立记录（默认 0，公告日≠赛场启用日，1–7 须标 low-confidence）。

安慰剂 / 实验登记 JSON 统一键（评审双方 最终锁定版）：
```json
{
  "data_version": "<sha256>",
  "table_data_version": "<sha256>",
  "contract_version": "1.2",
  "base_lag_days": 0,
  "lag_days": 1,
  "enactment_buffer_days": 0,
  "enactment_buffer_confidence": 1.0,
  "feature_watermark": "YYYY-MM-DD",
  "feature_watermark_min_lag_days": 2,
  "built_at": "<ISO8601>",
  "n_decisions": 0,
  "n_changed_revisions": 0,
  "n_changed_legal_pools": 0,
  "metrics": {"top1": 0.0, "top3": 0.0}
}
```

---

## 7. 审计引用登记（6 项，编号 0–5，对应审计产出）

| data_version | audit.json 路径 | 0 身份/上线 | 1 赛事版本映射 | 2 技能机制版本 | 3 时间穿越 | 4 规则合法性 | 5 数据血缘 | verdict | data_lineage_missing_data_version | quarantine_list |
|---|---|---|---|---|---|---|---|---|---|---|
| | `reports/version_integrity/audit.json` | pass/warn/fail/blocked | | | | | | | | |

> 任一项 `blocked` 或 `fail` → `dataset_quality = degraded`（当前项 0 已 blocked），**禁主结论**（A/B 诊断与敏感性分析照常）。`quarantine_list` 链接 `unverified_first_seen.csv`（unknown 仅审计不硬排除；quarantined 才排除），疑似未来英雄见 `AsOfPoolResult.suspected_future_hero_ids`；低置信度 buffer 另链接 `low_confidence_buffer.csv`。

---

## 9A. 旧结论复核登记表（配合协议 §9A）

> 已确认："之前结果都需要重新研究一遍。" **原始比赛 BP 记录保留不改写；复核 = 用新数据契约重建特征后重跑，不是删除历史。**
> 状态词：维持 / 修正 / 撤回 / 已撤回（leak_audit 终态，不重复撤回、不进新基线）。

| 被复核的旧结论ID | 旧结论 / 产物 | 旧结果（保留原数字） | 新实验ID | data_version | table_data_version | dataset_quality | base_lag_days / lag_days | enactment_buffer_days | 新结果（含 95% CI） | 判定 | 证据 / 备注 |

> **每行必须填 `dataset_quality`**：当前全部 `degraded`，只允许 A/B 诊断与敏感性分析，**禁主结论**；若复核结果要进主表，必须在 `certified` 数据上重跑。
|---|---|---|---|---|---|---|---|---|---|---|
| REV-01 | v29np 35.6% Top-3（845 纯 OOS，`bo7_blind_oos.md`） | 35.6% vs 23.6%，Δ +12.07pp [8.64,15.62] | | | | 0 / 0 | 0 | | | **A 组主复核对象**；1,203 集并列参考、不混算 |
| REV-02 | 845 手 BO7 盲测整体 | — | | | | | | | | 走 A/B/C/D 四组；B 双报告，C/D 主结论 |
| REV-03 | 91m 胜率资源价值 | β=+0.0308（已撤回） | N/A | N/A | N/A | N/A | N/A | N/A | **已撤回** | `leak_audit.md` §3；不再进入新基线 |
| REV-04 | 英雄质量 d_herowin | +3.03（已撤回） | N/A | N/A | N/A | N/A | N/A | N/A | **已撤回** | 同上 |
| REV-05 | 胜负分解英雄质量 AUC | 0.79（已撤回） | N/A | N/A | N/A | N/A | N/A | N/A | **已撤回** | 同上 |
| REV-06 | win_rate 先验五分位 | 76%→20%（已撤回） | N/A | N/A | N/A | N/A | N/A | N/A | **已撤回** | 同上 |
| REV-07 | 英雄协同/克制（`tyzy_pair_stats` / `camp_pairs` / `combo_counterfactual`） | | | | | | | | | 按 `revision_pair_key` 重算，禁止跨 revision 池化 |
| REV-08 | 价值模型 / 胜负预测（BTL / Elo / 分解） | | | | | | | | | 重审版本特征与未来信息（审计 1/2/3） |
| REV-09 | 多步搜索 / RL（MCTS / PIMC / Offline RL / PPO） | | | | | | | | | 先修环境与合法性（审计 4）再训练 |
| REV-10 | 历史负结果（ILP/CP-SAT、均衡族、S7、PIMC 等） | | | | | | | | | 保留原记录，必要时重检 |

---

## 8. 变更记录

| 日期 | 版本 | 变更 | 责任人 |
|---|---|---|---|
| 2026-11-21 | v1 | 初版；对齐契约 v1.1 与审计 6 项清单 | 研究方 |
| 2026-11-21 | v1.1 | 三参数分离（base_lag_days / feature_watermark≥2 / enactment_buffer_days），golden 六项判定，安慰剂 JSON 加 base_lag_days 与 buffer 字段 | researcher |
| 2026-11-21 | v1.2 | 加双 hash（data_version / table_data_version）；新增 §9A 旧结论复核登记表与复核字段；澄清 845 纯 OOS vs 1,203 in-sample 边缘为两个集合 | researcher |
| 2026-11-21 | v1.3 | 三态语义（known/unknown 默认保留/quarantined 排除）；`dataset_quality` certified/degraded（当前全部 degraded 禁主结论）；hero_registry 9 列、bp_decision_asof 17 列、asof_legal_pool exclude_unverified/AsOfPoolResult | researcher |
| 2026-11-21 | v1.4 | bp_decision_asof 扩为 20 列（+ban_count/sequence_template/rule_version）；0/3-ban 规则穿越约束与常量 | researcher |
| 2026-11-21 | v1.5 | B 组兼容策略锁定 pad-mask（remap/reject 降为敏感性变体）；新增 certified 量化门槛与上线日期外部查证分支 | researcher |
