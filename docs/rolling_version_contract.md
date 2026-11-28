# 滚动式版本完整性数据契约（v1.2）

> 适用范围：KPL BP 决策研究仓库全部派生数据、环境、评测与训练产物。
> 契约版本：`contract_version = "1.0.0"`（v1.2 地基修订：独立上线源三态 + 独立赛场缓冲 + 降级质量分级）。
> **当前实际数据质量 = `degraded`**：134 个官方页无上线日期、91m `hero_update_dates` 是改动日期、`first_year` 循环论证，因此 `hero_registry.first_seen` 全为 NaT、`first_seen_status` 全为 `unknown`。**不得因缺日期而把英雄全部排除，否则黄金数据集变空、流水线死锁。**
> 实现：`src/kplbp/versioning/{schema,asof}.py`；测试：`tests/test_versioning_schema.py`。
> 本文是**规范性**文档：`schema.py` 中的列定义与 `asof.py` 中的函数签名是唯一可执行真值。

---

## 0. 目标与非目标

**问题**：同一 `hero_id` 在不同版本机制/强度不同。静态 `HeroTable` + 无 as-of 过滤的 `DraftState.legal_mask()` 会把尚未上线的英雄、尚未生效的机制、已过期的强度快照泄漏到历史决策中；`reports/leak_audit.md` 还发现 91m 胜率快照提前一天泄漏次日赛果。

**目标**：建立**滚动式（rolling）版本完整性机制**——不删除历史数据，而是给每个决策行打上「该时点真实可见的版本视图」，让英雄强度、机制、组合/协同特征都按比赛时点解析。

**非目标**：
- 不做一次性整局作废（那是旧 `hero_reworks.py` 的做法，见 §11）。
- 不把模型/NLP 猜出的版本日期当成事实（见 §5）。
- 不用比赛数据自证英雄上线日期（见 §5.2）。

---

## 1. 命名空间与物理文件

| 类型 | 路径 |
|---|---|
| 派生表 | `data/processed/versioning/*.parquet` |
| 构建清单 | `data/processed/versioning/build_manifest.json` |
| 审计/报告 | `reports/version_integrity/` |
| 低置信缓冲清单 | `reports/version_integrity/low_confidence_buffer.csv` |
| 未验证上线英雄清单 | `reports/version_integrity/unverified_first_seen.csv` |
| 被拒行清单 | `reports/version_integrity/rejected_rows.csv` |
| 安慰剂结果 | `reports/version_integrity/placebo_lag_{1,3,7}.json` |

所有派生表 **append-only**：只追加新行/新版本目录，禁止回滚改写。每次重建产出新的 `data_version`。实验结果必须记录 `data_version` 与 `table_data_version`（见 §9）。

---

## 2. 双时态模型与查询语义

### 2.1 两条时间轴

| 轴 | 字段 | 含义 |
|---|---|---|
| **有效时间（valid time）** | `valid_from`, `valid_to`, `effective_date`, `first_seen` | 事情在游戏世界中何时为真 |
| **事务时间（transaction time）** | `ingested_at`, append-only 文件, `built_at` | 我们何时知道/写入这件事 |

`valid_from` / `valid_to` 为**左闭右开**区间：`valid_from` 当日命中，`valid_to` 当日不命中；`valid_to = null` 表示至今（+∞）。每个英雄的 revision 区间必须**按 `valid_from` 排序后首尾相接、无重叠、无空洞**，且 `revision_index` 从 0 起按 `valid_from` 顺序 +1 递增。

### 2.2 日期物理表示

- 日期列：parquet `date32`；pandas 表示为 tz-naive `Timestamp`（00:00）。
- `as_of_ts`：tz-aware `Asia/Shanghai`。`as_of_date` 是它的 tz-naive 上海本地日期，二者不一致即校验失败。
- 所有日期按 `Asia/Shanghai` 解释；不得混用 UTC 日期。

### 2.3 统一查询点（关键）

```
q = at - lag_days - enactment_buffer_days
命中条件：valid_from <= q < valid_to
```

两个 knob **语义不同、禁止合并**：

| 参数 | 默认 | 含义 | 谁设置 |
|---|---|---|---|
| `lag_days` | **0** | 查询时点的审计/安慰剂位移；正数=往过去移 | 评测层（主配置 0，安慰剂 +1/+3/+7） |
| `enactment_buffer_days` | **0** | 公告日（如营地 `modifyTime`）到 KPL 赛场实际启用版本的缓冲，必须 ≥0 | 构建层，来自 provenance；不确定时标 low-confidence |

`docs/hero_rework_filter.md` 已指出 `modifyTime` 不保证等于赛场启用版本，可加 1–7 天缓冲。该缓冲**必须**写入 `build_manifest.json` 与每个决策行（`enactment_buffer_days`, `enactment_buffer_confidence`），**不得**静默塞进 `lag_days`。缓冲取值不确定（`enactment_buffer_confidence < 0.5`）时进 `low_confidence_buffer.csv`，禁止当事实。

### 2.4 91m 特征水位（与上面两者分离）

`reports/leak_audit.md` §2 的修复是 91m 胜率快照统一至少早 3 天（`lag_days=2`）。这是**特征观察日**问题，由 `bp_decision_asof.feature_watermark` 独立约束（`feature_watermark <= as_of_date`，91m 类特征 ≥2 天），**不复用** revision 的 `lag_days`。把两者混用会让 combo 的 `revision_pair` 产生虚假的「上一版本」配对，破坏黄金数据集。

---

## 3. 六张表的列契约

### 3.1 `hero_registry.parquet`

| 列 | 类型 | 约束 |
|---|---|---|
| `hero_id` | int64 | 非空、唯一 |
| `hero_name` | str | 非空 |
| `first_seen` | date | 独立源存在时必填；`first_seen_source='unknown'` 时必须为 null |
| `aliases` | list[str] | 列表 |
| `source` | str | 非空（`camp` / `tianyuan` 等） |
| `first_seen_source` | str | 枚举 `camp` / `tianyuan` / `patch_notes` / `unknown` |
| `first_seen_confidence` | float | `[0,1]`；`unknown` / `quarantined` 必须为 `0.0` |
| `first_seen_status` | str | 枚举 `known` / `unknown` / `quarantined`（见 §5.2） |
| `proxy_first_use_date` | date\|null | **上线日期的上界，绝非上线日期**；仅用于疑似未来英雄审计（见 §5.3） |

独立上线源白名单 = `{camp, tianyuan, patch_notes}`。**禁止**用 `games`、`bp`、`data/processed/heroes.parquet(first_year)` 等比赛数据反推上线日——用它检查「未来英雄混入」得到 9857 局 0 局是同义反复，无意义。

### 3.2 `patch_events.parquet`（原始事实/来源留痕）

`event_id:str`（主键）, `source:str`(`camp`|`tianyuan`), `source_id:str`, `hero_id:int|null`（null=全局事件）, `version_label:str`, `effective_date:date`, `date_precision:str`(`day`|`version_only`|`unknown`), `change_class:str`（§4）, `severity:int`(0..3), `evidence:str`, `raw_ref:str`, `content_hash:str`(64 位 sha256), `ingested_at:str`(ISO-8601)。

`event_id` 为幂等键；重复 ingest 不产生新行。`content_hash` 由原始内容计算，用于去重与篡改检测。

### 3.3 `hero_revision.parquet`（时间轴主干）

`hero_id:int`, `revision_id:str`（主键）, `valid_from:date`, `valid_to:date|null`（右开）, `mechanism_break:bool`, `revision_index:int`, `change_class:str`, `first_change_id:str`（引用 `patch_events.event_id`）。

硬约束：`valid_from < valid_to`（非空时）；按 hero 分组区间连续无重叠；`revision_index` 按 `valid_from` 顺序从 0 递增；首段 `valid_from` 必须等于 `registry.first_seen`（当独立源存在）。

### 3.4 `tournament_patch.parquet`

`scope:str`(`tournament`|`season`|`match`), `scope_key:str`, `patch_id:str`, `effective_date:date`, `source:str`, `confidence:float`(`[0,1]`), `notes:str`。主键 `(scope, scope_key, patch_id)`。承载装备/地图/BP 规则等**非英雄专属**变化。

### 3.5 `bp_decision_asof.parquet`（黄金数据集，唯一 canonical 训练产物）

每行 **20 列**：

`decision_id:str`(主键), `match_id:str`, `game_index:int`, `step:int`, `as_of_ts:datetime`(Asia/Shanghai), `as_of_date:date`, `revision_map:dict[str,str]`（如 `{"105": "rev_105_02"}`）, `legal_hero_ids:list[int]`, `feature_watermark:date`, `expert_action:int`, `split:str`, `data_version:str`(64 hex), `enactment_buffer_days:int`, `enactment_buffer_confidence:float`(`[0,1]`), `first_seen_unverified:bool`, `degraded_hero_ids:list[int]`, `dataset_quality:str`(`certified`|`degraded`)。

`ban_count:int`（`games.parquet` 的 0/3/4/5 ban era）, `sequence_template:str`（`kpl` / `ranked_5` / `unsupported`）, `rule_version:str`（具体规则版本串）。

BP 规则 era 约束：`ban_count ∈ {0, 3}` 的对局**没有可验证模板**，必须标 `rule_version='rule_version_unsupported'` 并跳过规则套用，**禁止继承默认 4/5-ban 规则**（否则规则穿越）；4/5-ban 局用具体 `rule_version` 串。校验器会强制这一约束。

`degraded_hero_ids` = 池中 `first_seen_status != 'known'` 的英雄；非空则 `first_seen_unverified=True` 且 `dataset_quality='degraded'`。当前 ingest 现实下所有行均为 `degraded`。

硬 gate：`feature_watermark <= as_of_date`；`as_of_date` 与 `as_of_ts` 一致；每行 `data_version` 与 manifest 一致；每行 `enactment_buffer_days` 与 manifest 一致；`quarantined` 英雄不得混入池。任一失败则该行不得进入黄金数据集。

### 3.6 `build_manifest.json`

必填：`data_version`, `built_at`, `source_files[{path,sha256,rows}]`, `watermark`, `row_counts`, `contract_version`。
另需写入本契约要求的 provenance：`enactment_buffer_days`, `enactment_buffer_confidence`, `base_lag_days`, `dataset_quality`（当前实际为 `degraded`）。
v1 扩展：`table_hashes{表:sha256}` 与 `table_data_version`（§9）。

---

## 4. `change_class` / `severity` 判定原则

`change_class` 固定 8 类，不得新增自由文本：

| 类别 | 含义 | 典型证据 |
|---|---|---|
| `new_hero` | 英雄首次上线 | 官方公告/营地版本首次出现 + 独立源确认 |
| `rework` | 技能/定位重做 | 官方「重做」标签、技能组整体替换 |
| `mechanic` | 机制性改动（非整体重做） | 技能交互、位移/视野/目标选择改变 |
| `major_numeric` | 显著数值调整 | 幅度大或官方「调整」标签，足以改变 pick/ban |
| `minor_numeric` | 小幅数值微调 | 日常平衡性补丁 |
| `global_env` | 装备/地图/野区/经济等全局环境 | 全局版本说明，`hero_id=null` |
| `bp_rule` | BP 规则变化 | 4-ban→5-ban、征召模式调整，`hero_id=null` |
| `unknown` | 证据不足 | 隔离，禁止进入时间轴 |

`severity` 表示**对英雄强度的影响**（非对 BP 结构的影响）：

- `3`：`mechanism_break`，改变操作/机制/可用性（`rework`, `mechanic`）。
- `2`：`major_numeric`，强度显著变化，足以影响 pick/ban。
- `1`：`minor_numeric`，小幅微调。
- `0`：`global_env`, `bp_rule`, `unknown` 对单一英雄强度无直接影响；`bp_rule` 对 BP 结构的影响由 `tournament_patch` 表达。

判定冲突时**降级**到更保守的类别（宁可 `unknown` 隔离，不可猜成 `day`）。分类器输出只是候选，人工确认后才可升级。

---

## 5. `effective_date` 不确定时的隔离策略

### 5.1 `date_precision` 三态

| 值 | 含义 | 是否进入时间轴 |
|---|---|---|
| `day` | 官方明确日期 + 人工确认，`evidence` 含可追溯来源 | ✅ 可进 `hero_revision` 构建 |
| `version_only` | 仅有版本号无明确日期；`effective_date` 填保守占位（观测/公告日），`evidence` 必须以 `QUARANTINE` 开头 | ❌ 隔离 |
| `unknown` | 模型/NLP 猜测、营地 `modifyTime` 推断，或证据冲突 | ❌ 隔离 |

`schema.quarantine_mask(patch_events)` 返回需要隔离的行（`date_precision != 'day'`）。**构建阶段只消费未被隔离的事件。** 不得用模型猜的版本当事实；不得因为「猜的日期看起来合理」就填 `day`。升级为 `day` 必须人工 review 并产出新 `data_version`（append-only，不回滚）。

### 5.2 上线日期三态（v1.2，关键反死锁语义）

| `first_seen_status` | 判定 | 池行为 | 质量标记 |
|---|---|---|---|
| `known` | 独立源确认（`source ∈ {camp,tianyuan,patch_notes}`、`first_seen` 非空、`confidence>0`） | 按 `first_seen <= q` 正常过滤 | 不降级 |
| `unknown` | 无独立源，但比赛中有使用记录 | **默认保留在候选池**，不得伪造排除 | 记入 `degraded_hero_ids`，`first_seen_unverified=True`，`dataset_quality='degraded'` |
| `quarantined` | 证据冲突 | **硬排除**（混入池是硬 gate 失败） | 进 `unverified_first_seen.csv` |

当前 ingest 现实是全 `unknown`。若沿用"无日期即排除"，会让所有英雄被排除、黄金数据集变空。因此 **unknown 默认保留**；`exclude_unverified=True` 仅用于敏感性分析单独报告，永不作默认。缺失 `first_seen_status` 列的旧 registry 按 `unknown` 处理。禁止从 `heroes.parquet(first_year)`/比赛记录回填上线日期。

### 5.3 代理日期 `proxy_first_use_date`（上界，非上线日期）

`proxy_first_use_date` = 该英雄在 games 中最早出现日期，**只是真实上线日期的上界**（真实上线一定不晚于首次出现）。禁止把它当上线日期、禁止据此硬排除。

用途：当查询点 `q < proxy_first_use_date` 且该英雄在池内时，标记为「疑似未来英雄」，写入 `reports/version_integrity/suspected_future_heroes.csv`，**只审计不删除**。CSV 必须包含说明列：`note = "proxy_first_use_date is an UPPER BOUND of the launch date, NOT the launch date; use for suspected-future-hero auditing only"`（见常量 `asof.PROXY_FIRST_USE_NOTE`）。

---

## 6. 七类变化的处理规则

| 变化 | 落表 | 是否切 revision | 对 BP / combo 的影响 |
|---|---|---|---|
| **新英雄** | `patch_events(new_hero)` → `hero_revision` 首段（`valid_from=first_seen`, `revision_index=0`） | 是 | `first_seen` 之前从 legal pool 排除；历史对局若在 `first_seen` 前出现该英雄，标记数据异常隔离，而非删除整局 |
| **重做** | `patch_events(rework, severity=3, mechanism_break=true)` | 强制切段 | 跨段对局自然切到新 revision；`revision_pair` 随之改变；不整局作废 |
| **机制调整** | `patch_events(mechanic, severity=3)` | 强制切段 | 同重做；机制断点前后 combo 统计必须分层 |
| **大数值** | `patch_events(major_numeric, severity=2)` | 强制切段 | `revision_id` 变化 → combo 键变化；强度特征按新段取值 |
| **小数值** | `patch_events(minor_numeric, severity=1)` | 默认**不**切段（仅留痕）；可在 manifest 开关 `split_on_minor_numeric` | 不产生新 combo 键；但可在聚合时按 `change_class` 分层 |
| **装备/地图** | `patch_events(global_env, hero_id=null)` + `tournament_patch(scope=season)` | 否 | 影响全局环境特征与特征水位；不进 `hero_revision` |
| **BP 规则** | `patch_events(bp_rule, hero_id=null)` + `tournament_patch(scope=tournament/match)` | 否 | 改变 `legal_mask` 的规则参数（如 4-ban→5-ban）；规则版本必须与决策行关联 |

`unknown` 类一律隔离，不进入上表任何主干路径。BP 规则 era 的额外约束见 §3.5：0/3-ban 局必须标 `rule_version_unsupported` 并跳过规则套用。

---

## 7. Combo / Synergy 的版本语义（黄金数据集核心）

版本变动会直接改变英雄强度与 pick/ban，因此**同一对英雄在不同 revision 组合下是不同特征**。

- 组合特征键 = `revision_pair_key(A, B, row.revision_map)` = `"|".join(sorted([revision_A, revision_B]))`，例如 `"rev_101_b|rev_102_a"`。
- 键与顺序无关（排序后规范）；任一侧在 `revision_map` 中缺失时返回 `None`，**不构造伪特征**。
- 禁止跨 revision 池化 combo/synergy 统计；跨机制断点（`mechanism_break=true`）的组合统计必须分层。
- 只有 A、B 都通过 as-of 池校验且在 `revision_map` 中时，才构造组合特征。
- `quarantined` 英雄的组合特征不构造（其根本不在池内）；`unknown` 英雄的组合特征照常构造，但必须携带 `dataset_quality='degraded'`，禁止用于主结论。`exclude_unverified=True` 的敏感性变体单独报告。

---

## 8. Rolling 更新协议：`ingest → validate → build → gate → publish`

1. **ingest**：营地/天元增量拉取 → 计算 `content_hash` → 以 `event_id` 幂等 append 到 `patch_events`；记录 `source_files[{path,sha256,rows}]`。
2. **validate**：`schema.validate_table()` 六表 + `validate_references()` + `validate_manifest_alignment()`；失败行写入 `rejected_rows.csv`，**不阻塞已发布版本**。
3. **build**：只消费 `quarantine_mask == False` 且 `date_precision='day'` 的事件；构建连续无重叠的 `hero_revision`；生成 `bp_decision_asof` 每行 `revision_map` / `legal_hero_ids` / `feature_watermark` / `data_version` / buffer provenance；计算双 hash（§9）。
4. **gate**：泄漏检查（水位、as-of 一致）+ 安慰剂 +1/+3/+7 + low-confidence buffer 清单 + FRAGILE/ROBUST 判定 + 质量分级。
   - **硬 block（禁止 publish）仅限五类**：① `feature_watermark` 越界（> `as_of_date`）；② schema 校验失败；③ revision 区间歧义；④ `quarantined` 英雄混入池；⑤ `data_version` 与 manifest 不匹配。
   - **审计结论 BLOCKED ≠ publish 硬 block**：审计项 0（如 `first_seen` 全无独立日期、疑似未来英雄、low-confidence buffer）判 `BLOCKED` 是审计结论，得出 `dataset_quality='degraded'`；允许发布供诊断/敏感性分析，但**禁止 degraded 数据产生主结论**，也不得把审计 0 假装成通过。
5. **publish**：原子替换 `data/processed/versioning/*.parquet` 与 `build_manifest.json`；写 `reports/version_integrity/build_report.md`；记录新 `data_version`。

每步只追加新版本，不原地改写历史；任何一步失败都保留上一版可用产物（§12）。

---

## 9. `data_version` 与可复现性（双 hash）

| 字段 | 计算方 | 含义 |
|---|---|---|
| `data_version` | `rolling.compute_data_version(inputs: dict[str,Path], code_files)` | **输入快照 + 代码 hash**，是 build 幂等/触发键；每个决策行记录它 |
| `table_data_version` | `schema.compute_data_version(tables)` | **派生表内容 hash**，证明产物未被改写，供 `verify_manifest()` 校验 |

- `data_version` 变化 = 输入或代码变化，需要重建；`table_data_version` 变化 = 派生表内容变化。
- 实验结果必须同时记录两者；不同 `data_version` 的结果禁止直接比较。
- `schema.write_manifest(..., data_version=<输入hash>, table_data_version=schema.compute_data_version(tables), ...)`；`verify_manifest()` 优先校验 `table_data_version`，缺省时回退到 `data_version`（向后兼容）。

---

## 10. lag / 安慰剂 / 特征水位

- API 默认 `lag_days=0`（数学中性，用户签名硬约束）；评测主配置 revision lag = 0。
- 安慰剂相对 base 的 `+1/+3/+7`（`base_lag_days` 主配置为 0）；若未来改 base，档位 = base + {1,3,7}。
- 结果落盘 `placebo_lag_{1,3,7}.json`，必须包含：`data_version`, `table_data_version`, `contract_version`, `base_lag_days`, `lag_days`（绝对档位）, `enactment_buffer_days`, `n_decisions`, `n_changed_revisions`, `n_changed_legal_pools`, `metrics`。
- 判定：主指标在安慰剂下方向性翻转（显著性或效应符号改变）→ `FRAGILE`，禁止进论文主表；结论一致 → `ROBUST`。
- 91m 类胜率快照遵循 `feature_watermark ≥ as_of_date - 2d`，由特征侧独立约束。

---

## 11. 与旧 `hero_reworks` 的迁移兼容路径

旧 `src/kplbp/data/hero_reworks.py` 的 tier_b/tier_a 是**整局作废**（tier_b 仅留 24.9%，tier_a 5.1%），且 `last_major_date` 来自模型分类+公告文本，不能当事实。

1. 旧 `hero_valid_from_{tier}.csv` 的 `last_major_date` 作为**候选** `patch_events` 导入，但 `date_precision` 一律标 `version_only` 并隔离；不得直接当 `day`。
2. 人工确认少量关键条目后升级为 `day`，产出新 `data_version`。
3. 旧 `dropped_games`（含 `stale_hero_ids`）保留为审计记录；训练数据不再物理删除，改为在 `bp_decision_asof` 中全量保留 + as-of 过滤。
4. 双跑期：同时产出旧口径与 rolling 口径结果，记录 `legacy_no_data_version` 与新 `data_version`，对比至少 4 周。
5. 旧入口保留但默认关闭，最终弃用。

---

## 12. 失败时的降级策略

| 失败情形 | 降级动作 |
|---|---|
| 缺独立 `first_seen`（`status='unknown'`） | 该英雄**默认保留**在池并标 degraded，出 `unverified_first_seen.csv`；`exclude_unverified=True` 仅敏感性分析；全量缺日期时标记 `dataset_quality='degraded'`，禁止主结论，但不阻断诊断发布 |
| `effective_date` 不确定 | 留在 `patch_events` 隔离区，不进 revision；不得猜日期 |
| revision 区间冲突/重叠 | 整批 build 失败，保留上一版 `data_version`，冲突行写 `rejected_rows.csv` |
| `enactment_buffer` 不确定 | `confidence<0.5` 进 `low_confidence_buffer.csv`；主表可用但标 low-confidence，或整体降级 buffer=0 + 安慰剂 |
| 91m 特征水位不足 | 该行从黄金数据集剔除（不填 0、不外推） |
| build/gate 失败 | 不覆盖已发布表；报告标记 lock，等待人工介入 |

---

## 13. 对外 API（精确签名）

```python
# asof.py
resolve_revision(hero_id: int, at, revisions: pd.DataFrame, *,
                 lag_days: int = 0, enactment_buffer_days: int = 0) -> str | None
resolve_revisions(hero_ids, at, revisions: pd.DataFrame,
                  lag_days: int = 0, enactment_buffer_days: int = 0) -> dict[int, str]
asof_legal_pool(hero_ids, at, registry: pd.DataFrame, revisions: pd.DataFrame, *,
                lag_days: int = 0, enactment_buffer_days: int = 0,
                require_revision: bool = True,
                min_first_seen_confidence: float = 0.5,
                exclude_unverified: bool = False,          # 仅敏感性分析
                include_unverified: bool | None = None,    # 废弃反向别名
                return_details: bool = False) -> list[int] | AsOfPoolResult

AsOfPoolResult(legal_hero_ids, degraded_hero_ids, first_seen_unverified,
               suspected_future_hero_ids, dataset_quality)
suspected_future_heroes(hero_ids, at, registry, *, lag_days=0,
                        enactment_buffer_days=0) -> list[int]   # 仅审计
PROXY_FIRST_USE_NOTE  # "上界，非上线日期"，审计 CSV 必须带此说明
effective_query_point(at, *, lag_days=0, enactment_buffer_days=0) -> pd.Timestamp
revision_pair_key(hero_a: int, hero_b: int, revision_map) -> str | None
revision_pair_keys(hero_ids, revision_map) -> dict[tuple[int,int], str | None]
to_shanghai_date(at) -> pd.Timestamp | None
quarantine_mask(patch_events: pd.DataFrame) -> pd.Series

# schema.py
validate_table(name, df, *, registry=None, raise_on_error=True) -> ValidationReport
validate_hero_revision(df, *, registry=None, raise_on_error=True) -> ValidationReport
validate_bp_decision_asof(df, *, raise_on_error=True) -> ValidationReport
validate_manifest_alignment(manifest, decisions, *, raise_on_error=True) -> ValidationReport
read_table(name, path, *, validate=True) -> pd.DataFrame
write_table(name, df, path, *, validate=True) -> Path
append_table(name, new_rows, path, *, keys=None) -> Path
compute_data_version(tables) -> str
write_manifest(path, tables, *, source_files, watermark,
               enactment_buffer_days=0, enactment_buffer_confidence=1.0,
               base_lag_days=0, dataset_quality='degraded',
               data_version=None, table_data_version=None) -> dict
verify_manifest(manifest, tables) -> ValidationReport
unverified_hero_ids(registry, *, min_confidence=0.5) -> list[int]   # status != known
quarantined_hero_ids(registry) -> list[int]                        # 硬排除
low_confidence_buffer_decisions(decisions, *, min_confidence=0.5) -> pd.DataFrame
```

`at` 接受 `date` / `datetime`（tz-aware 转上海）/ `pd.Timestamp` / ISO 字符串。所有校验失败抛 `SchemaViolation`（含表名、行号、具体原因）。

---

## 14. 与 `DraftState.legal_mask()` 的对接（给 env 团队）

现有 `legal_mask()` 返回静态英雄表上的布尔掩码，缺少 as-of 英雄池过滤。接入方式（不改动已存在文件的前提下由集成层完成）：

1. 在 `DraftState` 初始化时接收 `as_of_date` 与 `asof_legal_pool(...)` 结果（或 `legal_hero_ids`），构造 `static_pool: set[int]`。
2. `legal_mask()` 中在现有 blocked 逻辑之后追加：`mask &= np.array([h in static_pool for h in table_ids], dtype=bool)`。
3. `revision_map` 用于强度/组合特征查表；同一对英雄用 `revision_pair_key` 取 combo 键。
4. 规则参数（4-ban/5-ban）从 `tournament_patch` 按 `as_of_date` 解析，避免规则穿越。

---

## 15. 遗留问题

- 营地 124 个英雄 JSON 的 `modifyTime` 与天元 3644 行调整的 `date_precision` 需人工分级，当前默认全部 `unknown` 隔离；`hero_version_changes.parquet` 含乱码，只作参考不直接 ingest。
- `enactment_buffer_days` 的取值需结合 KPL 赛场实际启用日人工标定（1–7 天区间），当前默认 0。
- 旧口径与新口径的 4 周双跑对比、FRAGILE/ROBUST 阈值需 评审 在评测协议中最终确认。
- 当前 `first_seen_status` 全为 `unknown` → 全量 `dataset_quality='degraded'`，仅可诊断/敏感性分析，禁止主结论；补齐独立上线源并人工确认后才能升级为 `certified`。
- `proxy_first_use_date` 是从 games 派生的上界，存在自我强化风险：它只能标记疑似未来英雄，不能作为上线事实或排除依据。
