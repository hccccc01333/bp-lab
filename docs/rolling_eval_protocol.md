# 滚动版本评测协议（Rolling Evaluation Protocol）

> 版本：2026-11-21（v1）
> 适用对象：KPLBPagentRL 中所有使用"版本化/时间化"数据的模型评测，含 A/B/C/D 四组对照、Benchmark F（跨版本泛化）、Benchmark G（英雄机制与组合协同适应）。
> 本文是**协议与纪律文档**，不含实现代码；实现由并行的数据契约 / 审计 / 流水线团队负责。
> 配套登记表：`reports/version_integrity/experiment_registry_template.md`。
> 引用术语对齐：`reports/bo7_blind_20261119.md`、`docs/algorithm_panorama_report.md`、`reports/leak_audit.md`、`reports/data_audit.md`。

---

## 0. 冻结现有基线（先读这一条）

在版本数据库与"完美数据集"（golden dataset）建成之前，**现有全部历史结果一律冻结**：

- **不删除、不回滚、不宣布失效**。已有报告与快照（`reports/bo7_blind_20261119.md`、`reports/selector_v29.md`、`docs/algorithm_panorama_report.md` 及其引用的 `reports/bench_*`）全部原样保留。
- 冻结语义是 **STALLED（暂停采信）**，不是 INVALID（证伪）：旧结果在"旧数据 + 旧模型 + 旧口径"封闭条件下是真实记录，但**不得作为当前结论引用、不得进入新排行榜、不得用于上线决策**。
- 每个冻结条目在登记表标记 `status = STALLED`，报告抬头注明"旧口径结果待复验"。
- 复验只有两条出路：(a) 在新契约下重跑并登记为 ACTIVE；(b) 保留为历史参考并写明"不可与 ACTIVE 结果直接比较"。**不存在"悄悄更新数字"这条路**。

### 0.1 当前已冻结的两组历史盲测数字（已澄清为两个不同集合，见 §11.1）

| 来源 | 样本 | 指标 | 状态 |
|---|---:|---|---|
| `reports/bo7_blind_oos.md`（**纯 OOS，A 组主复核对象**） | 2026-11 总决赛期 8 场 BO7 / 44 局 / **845 有效决策**（880 中 35 手因 KPL 6.2 规则判非法剔除） | ours v29np Top-3 **35.6%**、无策 D4.0 **23.6%**、配对 Δ **+12.07pp [8.64,15.62]** | STALLED / 旧口径结果待复验 |
| `reports/bo7_blind_20261119.md`（2026-11-19 修订版） | 2026-10，11 场 / 1,203 有效配对（11 系列赛、63 局；**in-sample 边缘，非纯 OOS**） | ours v29np Top-3 **46.4%**、无策 36.6%、Δ **+9.81pp [5.38,13.27]** | STALLED；历史参考并列登记 |
| `docs/algorithm_panorama_report.md` | test 2026-10（165 局 / 41 系列赛 / 3,300 决策） | `recent_window_prior` Top-3 0.285（当前最强基线） | STALLED；可作基线清单来源，不可作当前结论 |

> **已澄清（2026-11-21）**：845 与 1,203 **不是口径冲突，是两个不同的盲测集**——845 为 2026-11 纯 OOS（A 组主对象），1,203 为 2026-10 训练时窗边缘（仅历史参考）。**禁止混算、禁止互相换算。**

---

## 1. 核心研究问题

> 历史报告的准确率中，多少来自**真正学到的 BP 规律**，多少可能来自**过时的英雄信息**（重做、数值调整、机制变更、英雄池漂移）或**未来统计特征**（时间穿越泄漏）？

新增约束：英雄变动会**直接改变 BP 与组合**——某一英雄重做后，它的技能机制变了，与其搭配的组合/协同关系也变了；版本变动会让英雄强度和 ban/pick 分布直接变化。因此评测必须把"组合/协同表征是否随版本更新"作为一等公民（Benchmark G）。

四组与两个 Benchmark 只回答这一个问题，不回答"AI 是否能赢教练"：

- 所有 Top-k 指标都是**与（重建的）教练动作的一致率**，不是胜率，不能证明决策质量（`algorithm_panorama_report.md` §1 的 A/B/C 分层：本研究只触碰 A 层）。
- 结论必须落在"A→B→C→D 的差值/保持率"和 F/G 的 drop/recovery 上，禁止跨到 B/C 层。

---

## 2. 数据契约前置条件（任何模型进入评测前的硬门）

### 2.1 契约对象（契约 v1.1 定稿，本协议引用其路径与字段）

评测代码**不得**自行拼接版本/时间逻辑，必须调用下列契约对象：

**路径**：
- 表：`data/processed/versioning/{hero_registry,patch_events,hero_revision,tournament_patch,bp_decision_asof}.parquet`
- 清单：`data/processed/versioning/build_manifest.json`
- 审计产物与登记表：`reports/version_integrity/`

**六表精确列（顺序即契约顺序）**：

| 表 | 列 |
|---|---|
| `hero_registry` | `hero_id:int, hero_name:str, first_seen:date, aliases:list[str], source:str, first_seen_source:str, first_seen_confidence:float, first_seen_status:str('known'\|'unknown'\|'quarantined'), proxy_first_use_date:date\|null`（**最终 9 列**） |
| `patch_events` | `event_id:str, source:str('camp'\|'tianyuan'), source_id:str, hero_id:int\|null(全局), version_label:str, effective_date:date, date_precision:str('day'\|'version_only'\|'unknown'), change_class:str, severity:int(0..3), evidence:str, raw_ref:str, content_hash:str(64位sha256), ingested_at:str(ISO8601)` |
| `hero_revision` | `hero_id:int, revision_id:str, valid_from:date, valid_to:date(右开,null=至今), mechanism_break:bool, revision_index:int, change_class:str, first_change_id:str(引用 event_id)` |
| `tournament_patch` | `scope:str('tournament'\|'season'\|'match'), scope_key:str, patch_id:str, effective_date:date, source:str, confidence:float[0,1], notes:str` |
| `bp_decision_asof` | `decision_id:str, match_id:str, game_index:int, step:int, as_of_ts:datetime(tz-aware Asia/Shanghai), as_of_date:date(Shanghai tz-naive), revision_map:dict[str,str]（如 {"105":"rev_105_02"}）, legal_hero_ids:list[int], feature_watermark:date(≤as_of_date), expert_action:int, split:str, data_version:str(64位sha256), enactment_buffer_days:int, enactment_buffer_confidence:float, first_seen_unverified:bool, degraded_hero_ids:list[int], dataset_quality:str('certified'\|'degraded'), ban_count:int(0/3/4/5), sequence_template:str('kpl'\|'ranked_5'\|'unsupported'), rule_version:str`（**最终 20 列**） |
| `build_manifest.json` | `data_version(sha256), table_data_version(sha256), built_at(ISO8601), source_files[{path,sha256,rows}], watermark(YYYY-MM-DD), row_counts, contract_version("1.0.0"), table_hashes, enactment_buffer_days:int, enactment_buffer_confidence:float, base_lag_days:int, dataset_quality:str('certified'\|'degraded')`；当前实际状态 = `degraded` |

**关键约束**：

- `change_class` 固定 8 类：`new_hero | rework | mechanic | major_numeric | minor_numeric | global_env | bp_rule | unknown`。
- **独立上线日期源白名单** `first_seen_source ∈ {camp, tianyuan, patch_notes}`，置信度阈值默认 `0.5`。ingest 确认：134 官方页无上线日期、91m `hero_update_dates` 是**改动日期**、`first_year` 循环论证 → `first_seen` 全 NaT、`source=unknown`。**三态 `first_seen_status`**：`known` = 独立源确认；`unknown` = 无独立源但比赛中有使用记录（**默认保留在候选池，不得伪造排除**——若默认排除会使黄金数据集变空）；`quarantined` = 证据冲突（**排除**）。`proxy_first_use_date`（games 最早出现日，`date|null`）**仅作上界**，用于标记"疑似未来英雄"（q 早于 proxy_first_use 的池内英雄），出审计清单，**只审计不硬排除**；禁止当上线日期。
- `bp_decision_asof.data_version` 逐行必须与 `build_manifest.json.data_version` 一致（用 `validate_manifest_alignment(manifest, decisions)` 校验）。这是"黄金数据集"唯一 canonical 产物。
- **双 hash 语义**（澄清，integration 的 `rolling.py` 落盘）：`data_version` = 输入快照 + 代码 hash，是 build 触发键，也是每个决策行 `data_version` 的值；`table_data_version` = `schema.compute_data_version(tables)`，是派生表内容身份，供 `verify_manifest` 校验产物未被改写。**实验结果必须同时记录 `data_version`（触发/输入版本）与 `table_data_version`（产物内容版本）；`data_version` 变化代表输入或代码变化需重建，`table_data_version` 变化代表派生表内容变化。**
- **规则版本约束（schema 校验器强制）**：`ban_count ∈ {0,3,4,5}`（来自 `games.parquet` 的 ban era；`reports/data_audit.md` 记录 0-ban 3 局、3-ban 8 局、4-ban 6,383 局、5-ban 3,463 局）；`sequence_template ∈ SUPPORTED_SEQUENCE_TEMPLATES = {'kpl','ranked_5','unsupported'}`。**0/3-ban 局无可验证模板，必须标 `rule_version = BP_RULE_UNSUPPORTED`（值 `'rule_version_unsupported'`）并跳过规则套用；禁止继承默认 4/5-ban 规则，否则构成规则穿越。** 导出常量：`BP_RULE_UNSUPPORTED`、`UNSUPPORTED_BAN_COUNTS=(0,3)`、`SUPPORTED_SEQUENCE_TEMPLATES`。

**API 精确签名（asof.py）**：

```python
resolve_revision(hero_id: int, at, revisions: pd.DataFrame, *,
                 lag_days: int = 0, enactment_buffer_days: int = 0) -> str | None
resolve_revisions(hero_ids, at, revisions: pd.DataFrame,
                  lag_days: int = 0, enactment_buffer_days: int = 0) -> dict[int, str]
asof_legal_pool(hero_ids, at, registry: pd.DataFrame, revisions: pd.DataFrame, *,
                lag_days: int = 0, enactment_buffer_days: int = 0, require_revision: bool = True,
                min_first_seen_confidence: float = 0.5, exclude_unverified: bool = False,
                return_details: bool = False) -> list[int] | AsOfPoolResult
# AsOfPoolResult: legal_hero_ids, degraded_hero_ids, first_seen_unverified,
#                 suspected_future_hero_ids, dataset_quality
low_confidence_buffer_decisions(decisions, min_confidence: float = 0.5)
revision_pair_key(hero_a: int, hero_b: int, revision_map: Mapping[str, str]) -> str | None  # "|".join(sorted([revA,revB]))，任一侧缺失返回 None
to_shanghai_date(at); quarantine_mask(patch_events); compute_data_version(tables); verify_manifest(manifest, tables)
validate_manifest_alignment(manifest, decisions)
```

- **查询点** `q = at - lag_days - enactment_buffer_days`；解析语义 `valid_from <= q < valid_to`，左闭右开；`q == valid_from` 命中，`q == valid_to` 不命中，`valid_to=null` 为 +∞；`at` 接受 date/datetime/Timestamp，tz-aware 转 Shanghai，naive 按上海本地时间。**`lag_days` 与 `enactment_buffer_days` 同方向但语义/来源不同，必须独立记录；buffer 仅允许 ≥0。**
- `asof_legal_pool` 按输入顺序返回该时点已上线且被 revision 覆盖的英雄；**默认 `exclude_unverified=False`**，`unknown` 状态英雄**保留**（不得伪造排除），仅 `quarantined`、`first_seen > 查询点` 或无 revision 者排除；`return_details=True` 返回 `AsOfPoolResult`（含 `legal_hero_ids`、`degraded_hero_ids`、`first_seen_unverified`、`suspected_future_hero_ids`、`dataset_quality`）；实现 KPL 6.2 全局 BP 与 G7 盲选（`reports/data_audit.md` §规则结论）。
- 隔离策略：`date_precision != 'day'` 的事件必须用 `quarantine_mask(patch_events)` 过滤，**不得进入 revision 构建**（不得用模型猜的日期当事实）。
- **公告日 ≠ 实际启用日**：`docs/hero_rework_filter.md` 指出 `modifyTime` 是公告日而非 KPL 赛场实际启用日；`enactment_buffer_days`（默认 0，可选 1–7）用于此缓冲。**不得静默塞进 lag_days**；buffer 不确定时 `enactment_buffer_confidence < 0.5` → 标 **low-confidence**，进 `reports/version_integrity/low_confidence_buffer.csv`，禁止当事实（由 `low_confidence_buffer_decisions` 生成）。

### 2.2 Version Integrity Audit —— 6 项清单（Gate，auditor 定稿编号 0–5）

> **任何模型在数据未通过审计前，禁止进入 A/B/C/D 或 F/G 评测，禁止写 ACTIVE 结果。**
> 审计实现：`src/kplbp/versioning/audit.py`；CLI：`scripts/run_version_integrity_audit.py`；产物：`reports/version_integrity/audit.json` 与 `audit.md`。
> 前置数据源优先 `data/processed/versioning/*.parquet`，不存在则**优雅降级为 blocked 并写原因，绝不伪造 pass**。

| # | 检查项 | 判定要点 | 与本协议关系 |
|---|---|---|---|
| **0** | **英雄身份与上线时间** | 比赛日期 < hero `first_seen` 的 pick/ban 计数；`heroes.parquet.first_year`（从 games 反推）自证无效 → 判 **blocked**；仅 `first_seen_status='known'` 才 pass。**ingest 确认 134 官方页无上线日期、91m `hero_update_dates` 是改动日期、`first_year` 循环论证 → 全 NaT/source=unknown → 项 0 blocked → 数据集 `degraded`，不假装通过** | 决定 `dataset_quality`（§2.3）；`proxy_first_use_date` 仅上界，只审计不硬排除；`unknown` 默认保留；隔离名单落 `unverified_first_seen.csv`，疑似未来英雄进 `AsOfPoolResult.suspected_future_hero_ids` |
| **1** | **赛事版本映射** | 每场/每赛季匹配 `patch_events` 的比例与缺失率；不能只用日期/赛季号推断；缺表或覆盖低 → warn/fail | Benchmark F 的 `boundary_id` 与分层依据 |
| **2** | **技能机制版本** | game date 与 `hero_revision.mechanism_break`/`valid_from` 一致性；晚于机制重做仍用旧机制特征（或反之）的决策数；缺 `hero_revision` → blocked | Benchmark G 的 revision_pair 正确性 |
| **3** | **历史统计时间穿越** | as-of 特征做 lag=0/1/3/7 安慰剂看刀刃衰减；`build_dataset.py` 全量 9,857 局算 rate 是**确定的泄漏**；漏 lag 检验或发现衰减 → fail | V4 安慰剂纪律；`leak_audit.md` 已因此撤回多个结论 |
| **4** | **规则与合法性** | 逐手 BP 合法性、跨局已用英雄、禁用限制、不同赛制 `ban_count`；`expert_action` 被当前规则引擎判非法次数；**0/3-ban 局须 `rule_version='rule_version_unsupported'` 并跳过规则套用，不得套默认 4/5-ban 规则，单列不进规则合法性分母**（规则穿越） | 合法率必须为 1.0 或显式豁免 |
| **5** | **下游数据血缘** | 扫描 `data/models/`、`runs/`、`reports/`、`data/processed/*.npz` 中与版本/英雄特征相关产物，统计未记录 `data_version` 的文件数 | 结果登记规范性（§9） |

**审计输出契约**：每项 `{item, status(pass|warn|fail|blocked), metrics:{...}, evidence:[...], remediation:[...]}`；顶层含 `items[0..5]`、`per_season` 明细、`quarantine_list`、`fix_priority`、`verdict`、`data_lineage_missing_data_version`。任一项 `blocked`/`fail` → 数据集 `degraded`。

### 2.3 数据集质量分级（certified / degraded）与必记标识

**当前现实（ingest 确认）**：134 官方页无上线日期、91m `hero_update_dates` 是改动日期、`first_year` 循环论证 → `hero_registry.first_seen` **全为 NaT**、`first_seen_status=unknown`、`source=unknown`。因此**当前所有 golden dataset 只能是 `degraded`，尚不存在 `certified` 数据集**。三态中只有 `known`（独立源 + 置信度达标）计入 certified；`unknown` **默认保留在候选池**（不得伪造排除，否则数据集变空），`quarantined` 才排除。

**质量分级与使用边界（硬约束）**：

| `dataset_quality` | 判定 | 允许用途 | 禁止用途 |
|---|---|---|---|
| `certified` | 下述六项全满足（含审计项 0 pass、独立上线日期源 `known`） | 全部：A/B 诊断、**C/D 主结论、F/G Benchmark、论文主表** | — |
| `degraded` | 任一不满足；**当前所有数据集的实际状态**（审计项 0 blocked） | **A/B 诊断、敏感性分析、`exclude_unverified=True` 变体、探索性结果** | **禁止产生主结论**：C/D 主结论、F/G Benchmark 必须在 certified 上跑；若只能在 degraded 上跑，必须明确标注 **"探索性 / 不可进主表"**；禁止进论文主表 |

> **注意**：`dataset_status`（golden/degraded，见登记表模板 §0）与 `dataset_quality`（certified/degraded）是两个维度——前者描述产物完整性，后者描述数据可信度。**当前两者均为 degraded。**

**certified 判定（六项全满足）**：
1. `bp_decision_asof.data_version` 每行 64 位 sha256 且与 manifest 一致（`validate_manifest_alignment` 通过），且 `table_data_version` 经 `verify_manifest` 校验产物未改写；
2. 逐行 `feature_watermark ≤ as_of_date`；
3. `lag_days` 与 `enactment_buffer_days` 均显式登记（禁止依赖 API 默认或静默混用）；
4. 独立上线日期源为 `known`（`first_seen_status='known'` 且 `first_seen_source` 在白名单、`first_seen_confidence ≥ 0.5`）；当前全部 `unknown` 是 degraded 的主因；
5. 审计 0–5 无 `blocked`/`fail`；
6. `enactment_buffer_confidence ≥ 0.5`（否则 low-confidence，只进敏感性分析，不进主表）。

**certified 量化门槛（建议值，需与审计口径对齐后锁定）**：

| 维度 | 建议门槛 | 说明 |
|---|---|---|
| 独立上线日期覆盖 | `first_seen_status='known'` 且 `first_seen_confidence ≥ 0.5` 的英雄占比 **≥ 80%** | 全量 hero_registry 口径 |
| 关键赛季/版本覆盖 | test 2026-10 与 forward 2026-11 中出场英雄有独立上线日期的比例 **≥ 90%**，且**所有 `mechanism_break=true` 的英雄须覆盖** | 直接决定主结论与 F/G 是否可信 |
| 审计项 0 | 由 `blocked` 转 `pass` | 不假装 pass |
| 审计项 1–5 | 无 `blocked`/`fail` | 与六项判定一致 |
| 未覆盖英雄 | 记入 `unverified_first_seen.csv`，默认保留（`exclude_unverified=False`），只审计不硬排除 | 不允许用 `proxy_first_use_date` 冒充上线日期 |

> 已授权联网查找独立英雄上线日期（正在查证）。**若查得可信覆盖达到上述门槛 → 数据集升级 certified，可出主结论；若覆盖率不足 → 维持 degraded，仅出探索性结果、禁入主表。**

**降级与敏感性规则**：
- `exclude_unverified=True` 是**敏感性变体，不是默认**；`asof_legal_pool` 默认 `exclude_unverified=False`（`unknown` 保留）。True 变体必须单独报告、标 low-confidence、不得进主表。
- `proxy_first_use_date`（games 最早出现日）**仅作上界**，用于标记"疑似未来英雄"（q 早于 proxy_first_use 的池内英雄）并出审计清单，**只审计不硬排除**；不作为事实上线日、不进主表特征。
- 当前项 0 blocked → `degraded`；**不是"全部禁止评测"，而是"禁主结论"**（A/B 诊断与敏感性分析照常，但结果标注 degraded）。

**每次评测必须记录的标识（缺一即 degraded）**：

| 标识 | 来源 |
|---|---|
| `dataset_quality` | `certified` / `degraded`（当前全部为 degraded） |
| `data_version` | `build_manifest.json`（并与每行 decisions 一致）；触发/输入版本 |
| `table_data_version` | `build_manifest.json`；派生表产物内容版本，供 verify_manifest 校验 |
| `contract_version` | `build_manifest.json`，当前 `1.0.0` |
| `feature_watermark` | 最新特征时间戳；91m 类胜率快照须比 as_of 早 ≥2 天 |
| `base_lag_days` / 绝对 `lag_days` | 主配置与安慰剂档位，分别记录 |
| `enactment_buffer_days` / `enactment_buffer_confidence` | 公告日→赛场启用缓冲，独立于 lag 记录 |
| `independent_release_date_source` | `first_seen_status` 三态 + `first_seen_source` 白名单 + 置信度（当前全部 unknown） |
| `first_seen_unverified` / `degraded_hero_ids` | `bp_decision_asof` 逐行字段；配合 `unverified_first_seen.csv` 审计 |
| `git_commit` / 过滤档位 / 样本数 / 指标 CI | 运行配置与 bootstrap 输出 |

> 不同 `data_version` 的结果**禁止直接比较**；每次评估必须把 `data_version`、`table_data_version` 与 `contract_version` 写入结果。

### 2.4 过滤档位（filter tier）

| 档位 | 含义 |
|---|---|
| `T0_raw` | 仅规则合法性过滤，不做版本过滤；等价旧口径，仅历史对照 |
| `T1_asof` | `resolve_revision` + `asof_legal_pool` as-of；基本可用 |
| `T2_placebo_pass` | T1 且审计项 3 的 lag 安慰剂在 +1/+3/+7 通过（无方向性翻转） |
| `T3_clean` | T2 且审计 0–5 全 PASS、unknown change_class 已处理、G7 盲选正确建模、golden 判定通过 |

**默认对外口径为 `T3_clean` + golden**；`T0_raw` 只用于 A 组历史参考与诊断。

### 2.5 三参数分离与安慰剂落盘（已裁决，最终版）

> **裁决（已确认）**：契约 API `lag_days=0` 默认不动；采用双 lag 分离，并追加独立的 `enactment_buffer_days`。**三者在实验登记中必须分开记录，禁止静默混用。**

| 参数 | 含义 | 主配置 | 理由 |
|---|---|---|---|
| **revision `lag_days`**（`base_lag_days`） | 英雄上线/机制版本解析的查询回退 `q = at − lag_days − enactment_buffer_days` | **0** | `valid_from` 是事实生效日，用 0 才是正确语义；用 1 会把"今天生效的新版本"错映射成昨天版本，**污染 `revision_pair` 组合键** |
| **外部特征水位 lag** | 91m 胜率等 as-of 特征的观察日滞后 | **≥2**（由 `feature_watermark` 独立约束，不复用 revision lag） | `leak_audit.md` §2：91m 快照含次日结果，lag=0 corr+0.503/AUC 0.808，lag=1 掉到 −0.010/0.497；修复取至少早 3 天 |
| **`enactment_buffer_days`** | 公告日（`modifyTime`）→ KPL 赛场实际启用日的缓冲 | **0**（可选 1–7，须记录并标 low-confidence） | `docs/hero_rework_filter.md`：modifyTime 不保证等于赛场版本；**不得静默塞进 lag_days**；`enactment_buffer_confidence<0.5` 进 `low_confidence_buffer.csv` |

**安慰剂约定**（相对 base 的 +1/+3/+7）：
- `base_lag_days = 0`（主配置 revision lag）；绝对档位 `lag_days = base_lag_days + {1,3,7}` = {1,3,7}。
- 安慰剂必须**单独跑、不得混入主结果**；结果落盘 `reports/version_integrity/placebo_lag_{1,3,7}.json`，统一键（评审双方 最终版）：
  `{"data_version","contract_version","base_lag_days","lag_days","enactment_buffer_days","enactment_buffer_confidence","feature_watermark","feature_watermark_min_lag_days","built_at","n_decisions","n_changed_revisions","n_changed_legal_pools","metrics":{...}}`；
  另落 `placebo_summary.md` 汇总三档差异。
- **判定**：主指标在安慰剂下发生方向性翻转（显著↔不显著、效应符号改变）→ `FRAGILE`，**禁止进入论文主表**；lag=base 与安慰剂结论一致 → `ROBUST`。
- 三参数与 base 均已登记，口径冲突已消解（裁决记录见 §11.2）。

---

## 3. A/B/C/D 四组对照设计（基于 845 手 BO7 盲测集）

> 共同底座：同一 **845 手纯 OOS BO7 盲测集**（2026-11 总决赛期，8 场 / 44 局，`reports/bo7_blind_oos.md`）；2026-10 的 1,203 配对集为 in-sample 边缘，**仅作历史参考并列登记，不参与四组主结论**。同一 harness、同一指标实现、同一聚类 bootstrap、同一 seed 集合（42/43/44/45）。
> **唯一变化的轴**由各组定义，禁止一组内同时改数据与模型之外的东西。
>
> **前提声明（必须写进每组报告）**：英雄池随版本变化（新英雄上线、重做/机制变更、数值调整导致合法候选池与英雄强度变化）。因此 **A vs B 的差值混合了"状态/合法池修正"与"候选池版本变化"两个因素，只能用于诊断，不能当主结论**；**主结论必须由 C/D 的前向时间测试给出**。

### 3.1 A 组：旧数据 + 旧模型（历史参考）

| 项 | 定义 |
|---|---|
| 数据 | 旧管线产物（T0_raw，未做版本解析）；**主复核对象 = 845 纯 OOS（2026-11）**；`data_version` 记为冻结前历史版本 |
| 模型 | 冻结旧模型权重（v29np selector / 窗口先验），权重与 config 用 git commit 锁定 |
| 训练/测试 | **845 集为纯 OOS**（2026-11 总决赛期，selector OOS 边界之后）；1,203 集为 2026-10 in-sample 边缘，仅并列历史参考、不混算 |
| 指标 | 旧口径 Top-1/Top-3、合法率；历史值 v29np 35.6% vs 无策 23.6%（Δ +12.07pp [8.64,15.62]） |
| 状态 | **STALLED（主复核对象）**；1,203 集为 STALLED 历史参考，不进主结论表 |

### 3.2 B 组：修正版状态与合法池 + 旧模型（诊断组）

| 项 | 定义 |
|---|---|
| 数据 | 修正版状态 + 正确合法池（按 `bo7_blind_20261119.md` §1 三处修复：按 team_id 累计跨局池、`DraftState.legal_mask()`、G7 `BlindPickForSelector`），至少 T2_placebo_pass；合法池由 `asof_legal_pool` 生成 |
| 模型 | **完全沿用 A 的冻结权重**，不重训 |
| 训练/测试 | 测试集仍为 845 手；不重训故无新切分 |
| 指标 | 同 A，另记合法率与候选池覆盖率 |

**B 组两个硬约束**：

1. **旧模型输入维度与新版合法池兼容性——已锁定 `pad-mask`（决策）**：保持旧模型输入维度，新增候选 mask 为不可选、消失候选置零，仅对双方都在旧空间的候选打分；**A/B 全程一致采用，不得中途更换**。`remap` / `reject` **降级为敏感性变体**，只用于单独报告、不得进主表：若用 `remap`，跨 `mechanism_break` 的映射必须标注"机制已变，映射仅为兼容而非等价"；若用 `reject`，被剔除决策仍须保留在"完整有效样本"分母里。
2. **若合法候选池变化，必须同时报告两列**（双报告口径）：
   - **相同样本结果（matched-sample）**：A 与 B 都能打分的决策子集上计算，隔离"状态/合法池修正"纯效应；
   - **完整有效样本结果（full-valid）**：按修正版合法池判定为有效的**全部**决策上计算，不因旧模型不兼容而剔除，反映真实部署口径。
   - 两表并列；**任何结论必须两列方向一致才允许写**。

**A vs B 只诊断**：它回答"旧结果里有多少来自错误状态/错误合法池"，混合了状态修复与候选池变化，**不能归因给版本信息**，不得作为主结论。

### 3.3 C 组：修正版训练数据 + 重新训练（新前向时间测试）

| 项 | 定义 |
|---|---|
| 数据 | 修正版训练数据 T3_clean + golden；训练特征全部经 as-of + 版本解析 + `feature_watermark` 约束 |
| 模型 | 新训练（同模型族/同超参，仅换数据），**不引入版本特征**（与 D 的唯一差别） |
| 训练/测试 | 前向时间切分（§5），训练窗严格早于测试窗 |
| 指标 | Top-1/Top-3、合法率、候选池覆盖率、按赛季/版本分层 |
| 状态 | ACTIVE 候选；**主结论 1** |

### 3.4 D 组：修正版训练数据 + 版本特征 + 新模型

| 项 | 定义 |
|---|---|
| 数据 | 同 C（T3_clean + golden）+ 版本特征：`revision_id`、`change_class`、`mechanism_break`、patch 时间距离；组合层用 `revision_pair_key` |
| 模型 | 新模型（允许为处理版本/组合信息调整结构，如版本 embedding、组合通道），结构变更写入登记表 |
| 训练/测试 | 同 C 的前向切分，确保 C vs D 只差"版本/组合特征 + 模型结构" |
| 指标 | 同 C |
| 状态 | ACTIVE 候选；**主结论 2** |

**C vs D** 量化"显式版本/组合信息 + 版本感知模型"的增益：D 显著优于 C 说明历史准确率中确有可被版本信息解释的成份；D 不优于 C 但在 F/G 上更稳健，则支持"版本漂移主要靠时间窗口/外推能力而非版本 ID 记忆"。

### 3.5 四组一览

| 组 | 数据 | 状态/合法池 | 模型 | 重训 | 版本特征 | 角色 |
|---|---|---|---|---|---|---|
| A | 旧 T0_raw | 旧 | 冻结旧模型 | 否 | 无 | STALLED 历史参考 |
| B | 修正 T2+ | 修正 | 冻结旧模型 | 否 | 无 | **诊断 ONLY** |
| C | 修正 T3 + golden | 修正 | 新训练同族 | 是 | 无 | **主结论 1（前向时间测试）** |
| D | 修正 T3 + golden + 版本特征 | 修正 | 新模型 | 是 | 有（含 revision_pair） | **主结论 2（前向时间测试）** |

---

## 4. 指标定义（四组与 F/G 通用）

| 指标 | 定义 | 备注 |
|---|---|---|
| **Top-1** | 排序第一候选 == 教练实际动作比例 | 集合级标签按 `build_sequence(5)` 同口径 |
| **Top-3** | 教练动作落在前三的比例 | 配对口径见 `bo7_blind_20261119.md` |
| **合法率** | 输出落在 `asof_legal_pool` 内比例 | 必须 1.0 或显式豁免；非法率>0 判失败 |
| **候选池覆盖率** | 合法候选中被模型打分比例 | 解释 B 组兼容策略导致的覆盖率差异 |
| **NLL / ECE** | 概率质量与校准 | 输出概率时必报 |

> 指标一律是"与教练动作一致率"，**不是胜率**。

**分层报告（必须）**：赛季/版本（按 `tournament_patch` + `patch_events` 分桶，识别概念漂移的关键）；phase（ban/pick）；game_index（g1/g2-6/g7）；bo；side；时间子集（训练窗内/近窗/OOS——`bo7_blind_20261119.md` §3 中 10 月 Δ+12.43pp、11 月 OOS Δ+2.26pp，正是必须分层的原因）。

**统计不确定性**：主口径**系列赛聚类 bootstrap**（B=1000~5000，以系列赛为聚类单位）；配对比较用配对 bootstrap；多 seed 42/43/44/45；95% CI 跨 0 判不显著；小样本（n<30 系列赛）只给点估计 + n，标"描述性"，不宣称显著性。

---

## 5. 前向时间测试（forward chaining / walk-forward）

### 5.1 切分

沿用并收紧 `algorithm_panorama_report.md` §3/§4.8：

1. 固定训练起点：train ≤ 2026-08-31；
2. 验证窗：2026-09（调参，不用于结论）；
3. 主测试窗：2026-10（test，165 局 / 41 系列赛 / 3,300 决策）；
4. 前向 OOS 窗：2026-11（真实逐手 forward，8 系列赛 / 44 局 / 11 月前 8 天；必须来自真实归档，不可用 presumed 数据伪造）；
5. 需要更长链时按**月**滚动推进训练窗末端，每次只用"当时可得"数据重训/更新，测试下一月；每个滚动点记录 `data_version` 与 `feature_watermark`。

### 5.2 禁止行为（违反即作废）

- ❌ 用测试/前向窗数据调超参、选 checkpoint、选阈值；
- ❌ 把同日或 lag 窗口内对局放进频率先验/胜率快照（91m 事故根因）；
- ❌ 用全局重排/随机切分代替时间切分；
- ❌ 事后更换 lag_days 或过滤档位让结论变好看（先写 prereg 锁口径再运行，`algorithm_panorama_report.md` §3）；
- ❌ forward 窗为空时填 N/A 却继续按有数据报告；
- ❌ 把集合级重建标签当序列级标签用而不声明（S11：`algorithm_panorama_report.md` §4.10）；
- ❌ 对 `ban_count ∈ {0,3}` 的局套用默认 4/5-ban 规则模板——必须标 `rule_version='rule_version_unsupported'` 并跳过规则套用（规则穿越，schema 强制）。

---

## 6. Benchmark F：跨版本泛化协议

**问题**：训练旧版本、新版本比赛测试；观察重大英雄调整前后性能下降，以及少量新版本数据更新后的恢复速度。

### 6.1 版本边界（必须用 mechanism_break 事件）

- 边界 = `patch_events.change_class ∈ {rework, mechanic, major_numeric, new_hero, bp_rule}` 且对应 `hero_revision.mechanism_break = true` 的时点；
- `minor_numeric`/`global_env` 作弱边界单列；`unknown` 不计边界但需列出并说明处理；
- 每个边界生成 `boundary_id = (patch, event_class, effective_date)`，写入 benchmark 配置；
- `date_precision != 'day'` 的事件由 `quarantine_mask` 排除，不用于构造边界。

### 6.2 训练/测试窗口与度量

- **训练窗**：边界前 ≥60 天（与窗口先验默认 60 天对齐），全部 T3_clean + golden；
- **测试窗**：边界后按周分桶（w1…w8+），可注入少量新版本数据作"更新"；
- **对照**：同一模型在"无边界的普通时间切分"上跑，作为 version-agnostic 基线。

**Drop 度量**：`Drop_k = Metric_pre − Metric_post_wk`（主指标 Top-3），报绝对 pp 与相对 %；按 `change_class` 分类报告（检验"机制变化比纯数值变化掉得更多"）；对 `mechanism_break=true` 覆盖的英雄单独算受影响子集 drop。

**恢复曲线度量**：注入 `u ∈ {0, 100, 300, 1000}` 条新版本对局重训/更新，在固定 post 窗测 Top-3；`Recovery(u) = Metric_post(u) − Metric_post(0)`；`u*` = 使 `Recovery(u) ≥ 0.5 × Drop` 的最小 u（越小适应越快）；画曲线并给 bootstrap CI。

**Baseline**（各独立登记一行）：`no-update`（永不更新）、`full-retrain`（全部可见新数据）、`recent_window_prior`（60 天窗口，滞后 ≥2 天，作为"版本漂移靠时间窗口吸收"参照，`algorithm_panorama_report.md` §5.1）。

**判定**：若所有模型 drop/恢复曲线相近 → 历史优势主要来自"版本漂移的时间信号"；若版本特征模型（D 族）drop 更小或 u* 更小 → 记录"版本信息可加速适应"，但仍需 Benchmark G 排除"只记住版本 ID"。

---

## 7. Benchmark G：英雄机制与组合协同表征协议

**问题**：比较不同表征谁更好处理英雄重做与版本调整。用户追加要求：英雄变动会**直接改变 BP 与组合**，版本变动让英雄强度、ban/pick 变化；因此必须有**版本感知的组合/协同特征**。

### 7.1 五类表征（英雄对 / 组合层对照）

| ID | 表征 | 定义 |
|---|---|---|
| **G1** | **静态 hero 对 ID** | 控制组：英雄对身份固定编码，不含版本信息 |
| **G2** | **版本 pair embedding（revision_pair_key）** | 键 = `revision_pair_key(A,B,row.revision_map)` = `"|".join(sorted([revA,revB]))`；**同一英雄对在不同 revision 组合下视为不同特征，禁止跨 revision 池化统计** |
| **G3** | **动态技能特征（组合层）** | 技能数值/机制描述随时间变化的可观测特征，按对组合 |
| **G4** | **机制图谱（英雄对关系）** | 基于 `hero_registry` + `patch_events` 机制关系的图结构（GNN 输入） |
| **G5** | **持续学习** | 随新版本数据增量更新，不依赖固定 pair 表征 |

**组合特征构造纪律**：
- 只有 A、B 都在 `asof_legal_pool` 返回的合法池内且在 `revision_map` 中时才构造；任一侧缺失 → `revision_pair_key` 返回 None，**不构造伪特征**；`unknown` 状态英雄默认保留并标注 `first_seen_unverified`，记入 `reports/version_integrity/unverified_first_seen.csv` 审计；
- 降级：`exclude_unverified=False`（默认，`unknown` 保留）；`exclude_unverified=True` 仅用于敏感性分析，必须单独报告、标 `low-confidence`、不得进主表；`quarantined` 英雄始终排除；
- 登记每组的 `revision_pair 覆盖率` 与 `unverified 英雄数`（登记表模板 §5）。

### 7.2 公平性控制（逐条满足并记录）

1. **相同英雄空间**：五组用同一 `hero_registry` 基线空间；跨 `mechanism_break` 的英雄不增删空间，只改变表征值；
2. **相同 split**：完全相同的 train/val/test + forward 切分（§5），禁止为某类表征单独切分；
3. **相同计算预算**：固定 seed（42/43/44/45）、相同 epoch/step 上限、相同参数量级、相同 CPU 预算（i5-10200H 4c/8t 同款环境）；
4. **相同信息集**：不得让某类表征看到其他类看不到的字段；
5. **相同合法池**：统一 `asof_legal_pool`，非法率必须为 0。

### 7.3 指标与显著性

- 主指标：Top-1/Top-3、NLL、ECE、合法率、池覆盖率；
- 分层：`change_class`、`mechanism_break` 与否、重大调整前后、赛季；
- 显著性：系列赛聚类 bootstrap 配对比较（G2–G5 各自 vs G1），报 95% CI；5 类 × 多指标用 **Holm-Bonferroni** 校正，未校正的标"探索性"；
- 负结果纪律：小样本小幅正信号（参考全景报告 §4.6 S7）先标 PROMISING，全量复验后才升级；不显著就明确降级。

### 7.4 判定边界

- G 组只比较"表征/学习范式对版本变化的适应能力"，不跨到决策质量/胜率层；
- G5 优于 G2 → "适应来自更新而非记忆版本 ID"，是核心问题的直接证据；
- 所有表征在 mechanism_break 上 drop 相近 → "版本变化影响主要在数据分布层，表征选择不是瓶颈"。

---

## 8. 基线清单与契约接入

| 基线 | 契约接入点 | 备注 |
|---|---|---|
| **Frequency**（`uniform_legal`, `meta_prior`, `recent_window_prior`） | `asof_legal_pool` + `bp_decision_asof`；窗口受特征水位 lag 约束 | 窗口先验最强（Top-3 0.285）；91m 快照必须 ≥2 天 |
| **LightGBM** | 特征全部来自 `bp_decision_asof`，生成时间 ≤ watermark | 全景报告 §SESSION：ban −1~2pp，对照基线 |
| **Embedding**（`dron_opponent_embed`, `seq_opponent_gru`） | ID 经 `hero_registry` 映射；跨版本 ID 必须 reconcile | DRON-lite 首个超静态 meta 正信号（+3.1pp） |
| **Transformer**（`behavior_transformer`, `masked_bc`） | 序列按 `build_sequence(5)`；标签保真走审计项 4/3 | 完整版未实现，仅近似 |
| **GNN**（机制图谱，G4） | 图来自 `hero_registry` + `patch_events` 机制关系 | 仅 Benchmark G |
| **MCTS**（`gumbel_mcts_lite`, `pimc_determinization`） | 合法动作由 `asof_legal_pool` 提供；禁止用未来合法池 | PIMC 概率崩溃，机制检验基线 |
| **Offline RL**（`discrete_iql/cql`, `td3_bc_discrete`） | reward/next-state 同 as-of；禁用未来胜率 | 全线负结果，负对照 |

统一要求：每个基线在登记表写明 `data_version`/`contract_version`/`lag_days`/`feature_watermark`/过滤档位，并附审计 0–5 通过引用。

---

## 9. 结果登记规范（强制）

每个实验（A/B/C/D、F、G、安慰剂、复验）必须在 `reports/version_integrity/experiment_registry_template.md` 落一行，**必填**：

`experiment_id`、`data_version`、`table_data_version`、`contract_version`、`feature_watermark`、`base_lag_days`、绝对 `lag_days`、`enactment_buffer_days`、`enactment_buffer_confidence`、`independent_release_date_source`、`dataset_status(golden|degraded)`、`dataset_quality(certified|degraded)`、`ban_count`、`sequence_template`、`rule_version`（0/3-ban 必须为 `rule_version_unsupported`）、`git_commit`、`过滤档位`、`样本数`（决策数 + 系列赛数；B 组另列 matched/full-valid；注明是否剔除 unsupported 规则局）、`指标 CI`（系列赛聚类 bootstrap）、`audit_ref`、`placebo_ref`、`verdict(ROBUST|FRAGILE)`、`status(STALLED|ACTIVE|PROMISING|REJECTED|degraded)`；**复核实验另必填** `被复核的旧结论ID`、`旧结果`、`新结果`、`判定(维持|修正|撤回|已撤回)`。**`dataset_quality=degraded` 的结果禁止作为主结论**（C/D、F/G 及论文主表）。

**禁止**只更新报告正文而不登记；**禁止**覆盖旧行（新结果追加，与 `algorithm_panorama_report.md` §7 "不覆盖历史结果"一致）。缺失必填字段 → `degraded` → 禁作主结论。

---

## 9A. 旧结论复核（re-verification）总表

> 已确认（2026-11-21）：**"之前结果都需要重新研究一遍了"**。
> **总原则**：原始比赛 BP 记录（`data/` 下 raw 数据、系列赛 `bp_list`）**保留不改写**。复核 = 用新数据契约（`data/processed/versioning/*`，golden dataset）**重建特征后重跑**，不是删除历史、不是覆盖旧报告。所有旧报告与快照原样保留，只在登记表中追加状态。
> 状态词：**维持**（新口径下结论不变）/ **修正**（方向不变但数值或适用条件变化）/ **撤回**（新口径下不成立，须附 CI/安慰剂证据）/ **已撤回**（终态，不再进入新基线）。

| 旧结论ID | 旧结论 / 产物 | 旧状态 | 复核动作 | 新口径硬要求 | 优先级 |
|---|---|---|---|---|---|
| REV-01 | `v29np` **35.6% Top-3**（845 手纯 OOS BO7 盲测，`bo7_blind_oos.md`） | STALLED | 以 **845 纯 OOS 为主复核对象**，用 **golden dataset** 重跑；1,203 集（2026-10，in-sample 边缘）并列历史参考、不混算（§11.1 已澄清） | 必须写 `data_version` / `table_data_version` / `contract_version` / `base_lag_days` / `enactment_buffer_days` / `feature_watermark`；并列 35.6% 与 46.4% 两个历史值 | **P0** |
| REV-02 | 845 手 BO7 盲测整体 | STALLED | 走 **A/B/C/D 四组**（§3）：A 历史参考、B 诊断（双报告）、C/D 前向时间测试作主结论 | 双报告 matched/full-valid；A vs B 仅诊断；C/D 必须 golden + T3_clean | **P0** |
| REV-03 | 91m 赛事胜率"资源价值" β=+0.0308（原显著） | **已撤回**（`leak_audit.md` §3） | **不重复撤回**；登记终态"已撤回，不再进入新基线" | 若未来要用，须作为新实验从头做：golden dataset + `feature_watermark` ≥2 天 + 完整审计 | — |
| REV-04 | 英雄质量 `d_herowin` +3.03 | **已撤回**（同上） | 同上，仅登记终态 | 同上 | — |
| REV-05 | 胜负分解"英雄质量 test AUC 0.79" | **已撤回**（同上） | 同上，仅登记终态 | 同上 | — |
| REV-06 | win_rate 先验五分位 76%→20% | **已撤回**（同上，泄漏+同义反复） | 同上，仅登记终态 | 同上 | — |
| REV-07 | 英雄协同/克制：`tyzy_pair_stats.parquet`（40,206 行成对胜率）、`camp_pairs`、`combo_counterfactual_signal` | 待复核 | 按 **mechanism + `revision_pair_key`** 重算（§7.1 G2） | 同一英雄对在不同 revision 组合下视为**不同特征**，禁止跨 revision 池化；隔离英雄不构造，记入 `unverified_first_seen.csv` | **P1** |
| REV-08 | 价值模型 / 胜负预测（BTL、Elo、`win_signal_decomposition`、`series_value_dp`） | 待复核 | 重新审计版本特征与未来信息（审计项 1/2/3） | 全部 as-of 化；确认无 `build_dataset.py` 全量 9,857 局算 rate 的泄漏；胜负标签不可用则维持"不可测"边界 | **P1** |
| REV-09 | 多步搜索 / RL（MCTS、PIMC、Offline RL、PPO） | 待复核（多为负结果） | **先修环境与合法性**（`asof_legal_pool`、审计项 4）再训练 | 合法率必须为 1.0 才允许训练；禁用未来合法池；负对照基线需同 data_version | **P2** |
| REV-10 | 历史负结果（ILP/CP-SAT、均衡族、S7 降级、PIMC 概率崩溃等） | 保留原记录 | 保留原记录；**必要时**重检（仅当环境/数据口径改变时） | 无口径变化则维持原判定，不重复投入 | **P2** |

**复核纪律**：

1. 复核顺序 P0 → P1 → P2；P0 未完成前不得发布任何新主结论。
2. 每个复核实验必须在登记表填 `被复核的旧结论ID`、`旧结果`、`新结果`、`判定`（见登记表模板 §9A）。
3. 判定为"撤回"必须写明证据（95% CI / lag 安慰剂 FRAGILE / 审计 FAIL）；**原结论不得直接删除**。
4. REV-03~06 已因泄漏撤回，**不重复撤回、不进新基线**；登记终态即可，避免二次消耗。
5. 复核只重建特征层；**raw BP 记录永不改写**，旧报告永不覆盖。

---

## 10. 与并行团队的接口（不越界）

- 数据契约（表结构、API、lag 默认值、revision_pair_key）：**数据契约负责人**；本协议只引用路径/签名。
- 版本完整性审计（6 项实现、audit.json/md）：**审计方**；协议定义 Gate 语义，审计给出 PASS/FAIL 证据。
- 流水线 / 环境适配（bootstrap 运行、CI 产出）：**集成方**；协议给指标与登记口径。
- 英雄变动爬取归一化（`patch_events` 原始事件）：**ingest**。
- 本文档仅协议与纪律，不写代码、不改已存在文件。

---

## 11. 遗留问题（需 评审裁决）

1. **845 vs 1,203（已澄清，非遗留问题）**：lead 2026-11-21 查明为**两个不同的盲测集**——`reports/bo7_blind_oos.md` 的 **845 有效决策**（2026-11 总决赛期 8 场 / 44 局，纯 OOS；880 中 35 手因 KPL 6.2 非法剔除；v29np 35.6% / 无策 23.6% / Δ +12.07pp [8.64,15.62]）为 **A 组主复核对象**；`reports/bo7_blind_20261119.md` 的 **1,203 配对**（2026-10，11 场，in-sample 边缘；46.4% / 36.6% / Δ +9.81pp [5.38,13.27]）仅作历史参考并列登记。**禁止混算、禁止互相换算。** 注：`bo7_blind_oos.md` §2 对比表引用的是 10 月轮原报告 +14.7pp [11.5,17.8]，修订口径 +9.81pp 见 `bo7_blind_20261119.md`，引用时需注明版本。
2. **lag 口径（已由 裁决，闭环）**：契约 API 默认 `lag_days=0` 硬约束不动；采用**三参数分离**——revision `base_lag_days=0`（事实生效日语义，避免污染 `revision_pair`）、91m 类胜率快照由 `feature_watermark` 独立约束 ≥2 天（不复用 revision lag）、`enactment_buffer_days` 独立记录（默认 0，公告日≠启用日，1–7 天须标 low-confidence）。安慰剂相对 base 做 +1/+3/+7；登记 JSON 必须同时写 `base_lag_days`、绝对 `lag_days`、`enactment_buffer_days`、`feature_watermark`。已落入 §2.5 / §9 与登记表模板。
3. **B 组兼容策略（已锁定，闭环）**：决策采用 **`pad-mask`**（保持旧输入维度，新增候选 mask 为不可选、消失候选置零），A/B 全程一致、不得中途更换；`remap` / `reject` 降级为敏感性变体，跨 `mechanism_break` 的 remap 必须标"兼容非等价"，reject 剔除的决策仍留在 full-valid 分母。已写入 §3.2 与登记表模板。
4. **独立上线日期源（外部查证中）**：当前确实缺失（全 NaT / `first_seen_status=unknown`），审计项 0 判 **blocked**，数据集质量 `degraded`（不假装 pass）。已授权**联网查找独立英雄上线日期**，正在查证。**分支处置**：① 若查得可信覆盖并达到 §2.3 的 certified 门槛（known 且 confidence≥0.5 占比 ≥80%、关键赛季/版本覆盖 ≥90% 且机制断点英雄全覆盖、审计项 0 转 pass）→ 升级 **certified**，C/D 主结论与 F/G Benchmark 可正常产出；② 若覆盖率不足 → **维持 degraded**，仅出**探索性结果、禁入主表**。当前阶段 degraded 下 A/B 诊断与敏感性分析照常；`proxy_first_use_date` 仅审计不硬排除。门槛最终值须与审计口径对齐后锁定。
5. **forward 样本量**：2026-11 forward 仅 8 系列赛 / 44 局 / 前 8 天；F/G 版本边界样本是否足够支撑显著性，需在 prereg 评估，不足则只做描述性。
6. **审计 5 项数据血缘**：历史产物大量未记录 `data_version`，`data_lineage_missing_data_version` 可能很高；需集成流程在重建流水线时统一写入。

---

> 本文件为 v1；当 lag 口径裁决、审计产物落盘后按 §11 回填发布 v2。
