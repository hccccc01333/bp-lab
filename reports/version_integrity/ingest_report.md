# 英雄变动数据归一化 · ingest 报告

生成时间：2026-11-21T01:20:22+08:00 (Asia/Shanghai)
构建脚本：`scripts/build_version_events.py`；核心模块：`src/kplbp/versioning/ingest.py`
契约版本：`1.0.0`（与 `src/kplbp/versioning/schema.py` 的 TABLES 对齐）

> 历史快照说明：本文记录 ingest 阶段当时的 47/133。后续上线日期 v2 查证与契约 v1.2
> 已将池内 known 提升到 **127/133（95.5%）**；最新认证状态为 certified gate **2/4**、
> `not_certified`、`dataset_quality=degraded`、item1 `blocked`，以
> [audit.json](audit.json) 与 [audit.md](audit.md) 为准。本历史报告不改写当时数字。

---

## 0. 关键结论（先看这里）

| 指标 | 数值 |
|---|---|
| 输出事件数 `patch_events` | **3,647** |
| 输出英雄数 `hero_registry` | **134** |
| 输出 revision 数 `hero_revision` | **1,763** |
| 其中 mechanism_break revision | **1,683**（95.5%） |
| 隔离事件（不进 revision） | **2** |
| 跨源重复合并数 | **1,531**（其中 camp↔tianyuan 双源合并 1,529） |
| 编码修复率 | **不适用：0 处修复**（UTF-8 原始即正确，见 §2） |
| 中文名一致率 | **100%（288/288）** |
| `global_env` 事件 | **0**（源数据全部绑定 hero_id，见 §5.2） |
| `bp_rule` 事件 | **0**（同上） |
| `mechanic` 事件（重点关注） | **1,629** |
| data_version（输入+代码触发键） | `cf3db1a93aeb5abea6459a2709d6c59c2aad13e5f71e0c46d4f3354e96ca493b` |
| table_data_version（派生表内容身份） | `a19952af453ae3a6d80068290df93529c936493c3f052eca725c4b85e500a020` |
| watermark | `2026-11-19` |
| dataset_quality | `degraded`（86/133 池内英雄仍无独立上线日） |
| first_seen known（上线日接入） | **47**（133 英雄池覆盖 **35.3%**） |
| launch_date 与 proxy 冲突 | **0** |

---

## 1. 各源读入行数

| 源 | 路径 | 行数 | 说明 |
|---|---|---|---|
| camp 版本 JSON | `data/external/camp_hero_versions/*.json` | 124 文件 / **1,534 条** | 其中 `138.json`、`547.json` 为空数组（0 条），非错误 |
| tianyuan adjustments | `data/processed/tianyuan/2026-11-19/adjustments.csv` | **3,644** | 12 列；`source_id` 非空 1,638 行 |
| tianyuan details | `data/processed/tianyuan/2026-11-19/adjustment_details.csv` | **3,149** | 逐技能 old/new，仅用于数值幅度解析 |
| 交叉校验 parquet | `data/processed/hero_version_changes.parquet` | **1,534** | 仅供参考，不作为权威源；其 `date` 与 camp `modifyTime` 一致 |
| 官方英雄页 | `data/external/official_hero/*.shtml` | **134** | 上线日期缺口复核（见 §6） |
| 91m 更新日 | `data/processed/91m/hero_update_dates.parquet` | 2,373 | 是改动日不是上线日 |
| heroes | `data/processed/heroes.parquet` | 133 | `first_year` 循环论证 |

manifest 共登记 **265 个 source_files**（含 2 个脚本文件）的 sha256。

---

## 2. 编码校验（按评审纠正：不修复）

原始判断"乱码"来自 PowerShell `Get-Content` 的 Windows 控制台编码显示，**不是数据本身坏**。已用 Python 按 utf-8 读取并做布尔判断验证：

- `read_text_strict_utf8()`：124/124 个 camp JSON **UTF-8 解码全部通过**，`utf8_errors = []`。
- `json.loads()`：124/124 全部解析为 list。
- 未调用任何 `.encode('latin-1').decode('utf-8')` / gb18030 猜测性转换；**修复率 0 处**（0/124 文件）。
- 策略：UTF-8 解码失败 → **hard error**（抛 `UnicodeDecodeError`），不静默降级、不猜测编码。
- 中文名一致性（Python 布尔比较，非控制台肉眼比对）：camp 非空 `heroName` 288 条，与 `adjustments.csv` 按 `hero_id` 对齐后 **288/288 完全一致，一致率 100%**，mismatches 为空。camp 其余 1,246 条 `heroName` 为空，由注册表按 `hero_id` 补齐干净中文名。

---

## 3. 日期与去重

### 3.1 日期口径
- camp `modifyTime`（`2026-04-01 19:24:52`）本身已是 Asia/Shanghai 本地时间 → 直接取 date。
- tianyuan `modify_time`（`2026-04-01T11:24:52.000Z`）是 UTC → `tz_convert('Asia/Shanghai')` 后取 date。
- 已验证 1,534 对 camp↔tianyuan 匹配记录（按 `source_id` ↔ camp `id`）的日期 **100% 一致，0 冲突**。
- camp `timeVersion`（Unix 秒）与 `modifyTime` 1,534/1,534 一致，无内部矛盾。
- 分类失败或时间不可解析 → `date_precision='unknown'`；`effective_date` 使用文档化哨兵 `1900-01-01`，并在 `evidence` 写入 `QUARANTINE:...`。哨兵不是事实日期，下游必须按 `date_precision='day'` 过滤。
- 当前数据无"只有版本无可靠时间"的记录 → `version_only` 计数为 0；该分支已在代码中实现，供未来滚动数据使用。

### 3.2 去重
- 原始两源合计 1,534 + 3,644 = **5,178** 行 → **3,647** 条唯一事件，移除 **1,531** 条重复。
- 其中 **1,529** 条同时带 camp 与 tianyuan 引用（双源合并），**4** 条仅 camp（两源文本/技能明细有差异，保守不合并以免错误归并）。
- `event_id = "EV-" + content_hash[:16].upper()`，`content_hash` 仅由内容（hero_id / version / date / content / 规范化技能 old-new）计算，与 `ingested_at` 无关 → **append-only 幂等**。
- 已实测：重复运行（不加 `--no-append`）`existing_rows=3647, appended_rows=0`，`data_version` 不变。
- `source` 列严格保持 `camp` / `tianyuan` 枚举（合并事件取主源），两源引用全部写入 `raw_ref`。

---

## 4. 分类规则（透明、可审计）

优先级自上而下，命中即停；关键词与数值幅度全部写入 `evidence`，可逐条复核。`evidence` 字段格式示例：
`class=mechanic | sev=3 | label=平衡 | kw=位移+强化普攻+伤害 | max_delta=16.7% | delta@基础伤害:400->350(12%)...`

| 优先级 | change_class | 判定规则 | severity |
|---|---|---|---|
| 1 | `rework` | 含重做 / 重塑 / 玩法升级 / 定位调整 / 定位改为 / 修改定位 / 核心技能重做 / 整体重做 | 3 |
| 2 | `global_env` | 含全局调整 / 全体英雄 / 所有英雄 / 装备系统 / 地图机制 / 野区机制 / 野怪刷新 / 暴君刷新 / 主宰刷新 / 峡谷调整 / 赛季机制 等系统级词；按契约 `hero_id=null` | 3 |
| 3 | `bp_rule` | 含 BP规则 / 禁选规则 / ban位 / 选将规则 / 禁用规则 / 征召模式 / BP阶段 等；`hero_id=null` | 3 |
| 4 | `new_hero` | 含新英雄 / 新英雄上架 / 全新英雄 / 新增英雄 | 3 |
| 5 | `mechanic` | 含 机制 / 新增效果 / 移除效果 / 技能触发 / 触发 / 连招 / 控制 / 位移 / 击飞 / 眩晕 / 沉默 / 霸体 / 无法选中 / 打断 / 重置 / 衔接 / 击退 / 束缚 / 缴械 / 压制 / 浮空 / 闪现 / 预警 / 强化普攻 / 被动效果 / 刷新冷却 等；**并特别保护技能行为异常修复**：缺失修复 / 效果缺失 / 异常修复 / 释放异常 / 重复释放 / 不生效 / 失效 / 韧性 / 破甲 等 | 3 |
| 6 | `major_numeric` | 无前述关键词，且 old→new 数值相对变化 **max_delta ≥ 20%**（`NUMERIC_MAJOR_THRESHOLD=0.20`）；含伤害/生命/冷却/攻速/蓝耗/双抗/回复等幅度 | 2 |
| 7 | `minor_numeric` | 无前述关键词，有数值关键词或技能明细，但 max_delta < 20%（含无数值变化的修复类兜底） | 1 |
| 8 | `unknown` | 以上均无法判断 → 强制 `date_precision='unknown'`，隔离 | 0 |

数值幅度解析：从 `oldContent`/`newContent` 及 `newContent` 内 `A → B` 抽取数字，逐对计算 `|B-A|/|A|`，取最大值；`ad 加成`、`额外生命` 等混合表述按比例计算。阈值 20% 是可调常量，位于 `ingest.py` 顶部。

### 4.1 分类结果分布

| change_class | 数量 | 占比 |
|---|---:|---:|
| `mechanic`（关注：直接影响 combo） | **1,629** | 44.7% |
| `minor_numeric` | 1,695 | 46.5% |
| `major_numeric` | 219 | 6.0% |
| `rework` | 101 | 2.8% |
| `new_hero` | 1 | <0.1% |
| `global_env`（关注：影响大量英雄 pick/ban） | **0** | 0% |
| `bp_rule` | **0** | 0% |
| `unknown`（隔离） | 2 | 0.05% |
| 合计 | **3,647** | 100% |

> **关于 `global_env`/`bp_rule` 为 0**：已逐条检查"装备/地图/野区/兵线/主宰/禁用/选将"等词的所有命中记录，它们全部是**英雄专属**的装备收益调整、小地图特效修复、野怪伤害不触发装备等，并非系统级改动。按契约，`global_env`/`bp_rule` 的 `hero_id` 必须为 null，因此**没有把英雄专属记录误标为全局事件**。这是一项数据覆盖缺口，不是分类失败：若后续拿到装备/地图/野区/BP规则的独立公告源，append-only 追加即可自动进入这两类。

> **mechanic 偏保守**：为保证"技能触发/连招/控制/位移/新增效果/移除效果"不被数值类淹没，技能行为异常修复（如"减速效果缺失修复""重复释放修复"）也归入 mechanic。代价是 mechanic 占比较高；好处是任何影响 combo 的变动都不会被当作小数值改动忽略。审计时可用 `mechanism_break=true` 过滤。

### 4.2 各年份分布（day-precision 事件，共 3,645）

| 年 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 事件 | 74 | 288 | 218 | 209 | 165 | 344 | 438 | 303 | 266 | 743 | 417 | 180 |

---

## 5. 冲突与隔离

| 类别 | 数量 | 处置 |
|---|---:|---|
| camp↔tianyuan 日期/版本冲突 | **0** | 1,534 对全部一致 |
| 编码解码冲突 | **0** | UTF-8 全部通过 |
| 中文名不一致 | **0** | 288/288 一致 |
| 内容文本不一致导致未合并（保留两条独立事件） | 4 | 仅 camp，保守保留，不强行归并 |
| **`unknown` 隔离事件** | **2** | `effective_date=1900-01-01` 哨兵，`evidence` 含 `QUARANTINE:unknown`，不进 revision |

两条隔离事件明细：

| event_id | hero | 主源引用 | 原因 |
|---|---|---|---|
| `EV-12F83836494E751A` | 107 赵云 | camp:id=1692 / tianyuan:adjustment_id=32 | `content` 为空、无技能明细，无法判断变化类别 |
| `EV-CE4354DCD6D237D8` | 105 廉颇 | camp:id=1018 / tianyuan:adjustment_id=7 | `content`="职业属性调整"、无 old/new 明细，无法判定机制或数值 |

`new_hero` 唯一事件 `EV-FE9F971EE21A39A3`（hero 154 花木兰，2015-12-30，content=新英雄上架）标记为 `launch_date_unverified`，其 `effective_date` 是公告/改动日，**不是独立核实的首发日**。

---

## 6. 独立上线日期：联网查证接入（滚动闭环）

### 6.0 原始缺口复核（仍成立，作为排除逻辑的依据）

- `data/external/official_hero/*.shtml`（134 个）：**0** 个文件含 `YYYY-MM-DD` 日期模式；**0** 个含上线关键词。`首发` 仅出现在刘备技能描述"首发弹丸"。
- `data/processed/91m/hero_update_dates.parquet`（2,373 行）：改动/更新日，只是存在性下界。
- `data/processed/heroes.parquet.first_year`：由 games pick/ban 反推，循环论证，**禁止作为上线日**。

### 6.1 新接入：`data/external/hero_launch_dates/hero_launch_dates.csv`

CLI 新增 `--launch-dates`（默认路径即上文件）与 `--pool-heroes`（默认 `data/processed/heroes.parquet`，定义 133 英雄池）。接入规则：

- CSV 48 行中，hero_id=646（刀锋宝贝，2026-11-17）**不在 133 英雄池**，排除；剩余 47 行全部满足 `launch_date` 非空、`confidence >= 0.5`（0.5~0.8）。
- 证据来源映射：`official_patch_notes`（21 条）与 `official_site_article`（26 条）→ 契约白名单 `patch_notes`；`first_seen_source='patch_notes'`，`first_seen_status='known'`，`first_seen_confidence` 取 CSV 原值。
- 结果：**known = 47 / 133 = 35.3%** coverage；其余 86 个池内英雄仍 `first_seen=NaT / status='unknown' / confidence=0.0 / source='unknown'`。hero_registry 共 134 行（保留 646 以维持引用完整性），故全表 unknown 计数为 87。
- 逐条证据（`source_url` + `notes`）记录于 `build_manifest.json → launch_dates_ingest.evidence`（47 条）。**schema v1.2 的 hero_registry COLUMNS 仅 9 列，不含 `first_seen_evidence`**，因此不新增列、不污染 `aliases`；证据只在 manifest 与本报告留痕。

### 6.2 关键一致性检查：launch_date > proxy_first_use_date

对每个接入英雄比对联网上线日与 games 中最早被 pick/ban 的日期：

- **冲突英雄数 = 0**（47 条全部 `launch_date < proxy_first_use_date`，最小差值为 hero 184 蔡文姬 -1,351 天）。
- 因冲突数为 0，没有日期被降级；47 条全部保留 `known`。
- **冲突处置策略（已写入代码与 manifest）**：若未来出现 `launch_date > proxy_first_use_date`，说明"上线日晚于实际被 pick 日"，该日期不可信。选择**降级为 `unknown` / `first_seen=NaT` / `confidence=0.0`，并记录冲突明细**，而不是置 `quarantined`。理由：`quarantined` 在 `asof_legal_pool` 中是**硬排除**，会把这些英雄在冲突日期之前的真实对局误判为非法；降级为 unknown 则保留在 degraded 池并交由审计清单处理，既不使用错误日期排除历史，也不凭空删除真实决策。

> 任何需要上线日的下游仍须显式处理剩余 86 个 unknown 英雄；**绝不能用 `modifyTime` 或 `first_year` 替代**。

### 6.3 proxy_first_use_date（审计上界，非上线日期）

按 契约 v1.2 允许，单独从 `data/processed/games.parquet`（9,857 局）派生 `proxy_first_use_date`：取 `picks_blue / picks_red / bans_blue / bans_red` 四个列表中每个英雄最早出现的 `date`，作为**上线日期的上界**（存在性证据）。

- 133/134 个英雄有 proxy（年份分布 2020:97 / 2021:9 / 2022:3 / 2023:5 / 2024:9 / 2025:5 / 2026:5），与 实测参考值一致。
- 用途仅为 `asof_legal_pool(return_details=True).suspected_future_hero_ids` 的**审计污染清单**：`q < proxy_first_use_date` 仅表示"疑似未来英雄"，不静默剔除。
- 已复验：以全英雄池调用 `asof_legal_pool(..., return_details=True)`，2020-03-18 首局有 86 个 suspected（全池 134），2023-08-09 有 19 个；向量化统计 **9,692 / 9,857 局候选池含疑似未来英雄**，与 实测一致。`suspected_future_heroes()` 与 `asof_legal_pool()` 均返回非空清单。
- **`proxy_first_use_date` 是上界，不是上线日期；禁止写入 `first_seen`，禁止用于 `dataset_quality='certified'` 判定。** 本数据集仍有 86 个池内英雄无独立上线日，`dataset_quality` 保持 `degraded`。

---

## 7. hero_revision 构建

- 仅 `date_precision='day'` 的 3,645 条事件进入时间轴；2 条隔离事件排除。
- 每个英雄按 `effective_date` 升序；**同一天的事件先聚合为一个边界**，避免零长度区间。
- `mechanism_break = change_class in {rework, mechanic}`，每个 mechanism_break 开启新 revision；`major_numeric`/`minor_numeric` 只更新当前 revision 的聚合属性，不强制切分。
- `valid_to = 下一个 revision 的 valid_from`（左闭右开），最后一个为 NaT（至今）。
- `revision_id` 由 `(hero_id, first_change_id, valid_from, change_class)` 哈希派生，重建稳定；`revision_index` 从 0 开始。
- 结果：**1,763** 个 revision，覆盖 **134** 个英雄，其中 **1,683** 个 `mechanism_break=true`；每个英雄的 revision 区间经自检**无重叠、无空洞、末段开放**。

---

## 8. 输出与自检

| 文件 | 行数 / 状态 |
|---|---|
| `data/processed/versioning/patch_events.parquet` | 3,647 行 / 13 列 |
| `data/processed/versioning/hero_registry.parquet` | 134 行 / 9 列 |
| `data/processed/versioning/hero_revision.parquet` | 1,763 行 / 8 列 |
| `data/processed/versioning/build_manifest.json` | 双 hash / watermark / 268 个 source_files / v1.2 provenance / 47 条上线日证据 |

自检结果：

- 独立读回 parquet：列名、类型、行数符合契约；`content_hash` 均为 64 位小写 hex 且唯一；`event_id` 唯一；`source`/`change_class`/`date_precision` 均在枚举内；`severity` ∈ [0,3]。
- 用 `schema.read_table()` + `schema.validate_table()` 逐表校验：三表全部 **OK**；`validate_references()` 无错误（`first_change_id` 全部可在 patch_events 中找到）。
- hero_revision 逐英雄区间检查：**0 个 gap / 0 个 overlap / 0 个非正长度区间**，`revision_index` 严格 0..n-1。
- append-only 重跑：`existing_rows=3647, appended_rows=0`；同一份代码与输入下 `data_version` / `table_data_version` 均不变。
- 本地 `python .tmp/verify_deliverables.py`（`$env:PYTHONPATH='src'`）：`verify_manifest(manifest, tables=tables)` 返回 **errors=[] warnings=[]**；三表 schema 校验 OK；`validate_references` errors=[]。
- manifest 已含 `data_version`（输入+代码）、`table_data_version`（派生表内容）、`dataset_quality='degraded'`、`base_lag_days=0`、`enactment_buffer_days=0`、`enactment_buffer_confidence=1.0`、`feature_watermark_min_lag_days=2`、`table_hashes`、`row_counts`、`contract_version`。

### 契约列说明
基线契约要求 hero_registry 5 列（hero_id, hero_name, first_seen, aliases, source）。并行开发的 `schema.py` v1 额外要求 `first_seen_source`、`first_seen_confidence`、`first_seen_status`、`proxy_first_use_date`；本脚本已全部输出并对齐，且这些列正是"独立上线日隔离"的可审计载体。`patch_events` 严格 13 列，`hero_revision` 严格 8 列，无多余列。

---

## 9. 已知局限

1. **上线日期覆盖不完整**：133 英雄池中 47 个有联网查证的独立上线日（35.3%），其余 86 个仍 `first_seen=NaT`；`new_hero` 唯一事件（花木兰 2015-12-30）来自公告文本，无联网证据，仍标 `launch_date_unverified`。上线日期中 26 条来自官网文章（置信度 0.5~0.7），部分是"重塑上线"日而非最初获取日（如艾琳），需要人工复核。
2. **无系统级事件源**：`global_env`/`bp_rule` 计数为 0；装备/地图/野区/BP 规则变动未作为独立事件爬取，当前源全部绑定 hero_id。
3. **2 条低信息事件隔离**：content 为空或过于笼统，无法分类；需人工补注后才会进入 revision。
4. **4 条 camp-only 事件**：两源文本/技能明细不一致，保守未合并，可能存在与 tianyuan 事件的语义重复。
5. **分类是关键词 + 阈值规则，不是语义模型**：机制词表刻意偏保守（mechanic 44.7%）；数值幅度解析对"混合比例/成长系数"只能近似。所有判定都写入 `evidence` 供人工复核与阈值调优。
6. **`date_precision='day'` 不等于"官方生效日"**：`modifyTime` 是公告/改动时间，与赛事实际采用日之间可能存在 enactment buffer；该 buffer 属于下游决策层，本 ingest 不做猜测。
7. **append-only 的代价**：已存在事件的 `raw_ref` 不会因后续批次新增来源而回填（历史行不覆盖）。若需双源引用补全，只能在新增批次中以新事件形式出现，或走人工迁移流程。

---

## 10. 复现命令

```bash
python scripts/build_version_events.py \
  --camp-dir data/external/camp_hero_versions \
  --adjustments data/processed/tianyuan/2026-11-19/adjustments.csv \
  --details data/processed/tianyuan/2026-11-19/adjustment_details.csv \
  --out data/processed/versioning \
  --contract-version 1.0.0 \
  --games data/processed/games.parquet \
  --launch-dates data/external/hero_launch_dates/hero_launch_dates.csv \
  --pool-heroes data/processed/heroes.parquet
# 全量重建（忽略已有 patch_events）：
# python scripts/build_version_events.py --no-append
```

`data_version = sha256(canonical_json({contract_version, source_files:[{path, sha256, rows, kind}]}))`，输入覆盖全部 camp JSON、两份 tianyuan CSV、交叉校验 parquet、134 个 shtml、两份 hero 元数据 parquet、`games.parquet`（proxy 上界）、`hero_launch_dates.csv`（上线日）、`heroes.parquet`（133 池定义），以及 `ingest.py` + `build_version_events.py` 两个脚本的字节内容。

`table_data_version = schema.compute_data_version({hero_registry, patch_events, hero_revision})`，由 manifest 写入并与 `verify_manifest` 重算值一致。

> 版本变更说明：本次改动构建脚本并新增 `hero_launch_dates.csv` / `heroes.parquet` 两个输入，`data_version` 由上一版的 `5bbb44...` 变为 `cf3db1...`（输入+代码哈希按设计必然变化）。`table_data_version` 因 47 个 `first_seen` 由 NaT 变为真实上线日而由 `adde56...` 变为 `a19952...`。修复完成后重复运行已验证两个哈希均稳定不变。
