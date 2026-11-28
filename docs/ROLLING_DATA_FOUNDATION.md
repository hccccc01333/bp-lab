# 滚动式版本完整性数据地基 —— 交付总览

> 2026-11-21 最终状态：独立上线日期 **127/133（95.5%）**，审计项 0 已转 `pass`；
> 项 2/3/5 为 `warn`，项 1（赛事版本映射）仍为 `blocked`。certified gate **2/4**、
> verdict **`not_certified`**，`dataset_quality=degraded`：只能做 A/B 诊断与敏感性分析，
> 不能产出主结论。状态以 [audit.json](../reports/version_integrity/audit.json) 的
> item 记录与 `certified_gate` 为准；详见
> [certification_progress_20261121.md](../reports/version_integrity/certification_progress_20261121.md)。

> 2026-11-21。本文是本次「版本/英雄变动地基问题」的总入口。
> 结论先行：**地基已建成并可滚动运行，但当前数据仍是 `degraded` / `not_certified`，不能产出主结论。**

## 0. 一句话结论

过去的问题不是"历史 BP 数据错了"，而是"历史数据的使用方式错了"——用今天的英雄属性和全量统计解释过去的决策，构成时间穿越泄漏。本次交付了一套**双时态 as-of 数据契约 + 黄金数据集 + 量化审计 + 滚动更新流水线**，让每个决策都能追溯到「什么时间、什么版本、什么英雄机制下的决策」。

## 1. 已交付的六个组件（初始交付均为新建文件；后续做数据更新与可靠性加固）

| 组件 | 核心文件 | 作用 |
|---|---|---|
| ① 数据契约 | `src/kplbp/versioning/schema.py`、`asof.py`、`docs/rolling_version_contract.md` | 6 张双时态表、as-of 解析、双 hash manifest、降级语义 |
| ② 爬取数据归一化 | `src/kplbp/versioning/ingest.py`、`scripts/build_version_events.py` | 营地 124 JSON + 天元 3644 行 → 3,647 事件 / 1,763 revision |
| ③ 版本完整性审计 | `src/kplbp/versioning/audit.py`、`scripts/run_version_integrity_audit.py`、`reports/version_integrity/audit.{json,md}` | 6 项量化审计 + certified 门槛达成度 |
| ④ 滚动流水线 + 黄金数据集 | `src/kplbp/versioning/adapter.py`、`rolling.py`、`scripts/build_rolling_dataset.py`、`data/processed/versioning/bp_decision_asof.parquet` | 逐决策 as-of 数据集、增量 append、gate、回退 |
| ⑤ 评测协议 | `docs/rolling_eval_protocol.md`、`reports/version_integrity/experiment_registry_template.md` | A/B/C/D 对照、Benchmark F/G、旧结论复核表 |
| ⑥ 上线日期查证 | `data/external/hero_launch_dates/`、`reports/version_integrity/hero_launch_date_research_v2.md` | 独立查证上线日期 127/133（95.5%，门槛①已达成；仍有 6 位 unknown） |

## 2. 黄金数据集（唯一 canonical 训练产物）

`data/processed/versioning/bp_decision_asof.parquet`

- **183,568 行**，20 列，每行一个 BP 决策，带 `revision_map` / `legal_hero_ids` / `feature_watermark` / `data_version`
- 数据版本（manifest 与 golden 每行一致）：`6e10a25bb60848a105ab28d443fb3345be4737f9edd00016f1e7b1f9c98ef9b9`
- `table_data_version`：`1bdfa7fed4d3583038e51b31e76daf717bedab269e705082eed4f65dc0c2ea8c`
- 16 种 `rule_version`（逐局按 ban_count / 先手 / bo 驱动，不写死 5-ban）
- **水位越界 0 行、data_version 一致性 ✓、verify_manifest 零错误**
- 上线日期：133 英雄池内 known **127**、unknown **6**、quarantined **0**
- 测试：初始交付 `pytest tests/test_versioning_{schema,rolling}.py` → **33 passed**

## 3. 审计结论（verdict = `blocked`，certified gate 2/4，`not_certified`）

| # | 审计项 | 状态 | 核心数字 |
|---|---|---|---|
| 0 | 英雄身份/上线时间 | **pass** | 独立上线日 known 127/133=95.5%；代理上界疑似污染 9,692/9,857 局（98.3%）|
| 1 | 赛事版本映射 | **blocked** | 已验证赛事版本 0/9,857；正式服日历仅覆盖 4,586 局，5,271 局（53.47%）无覆盖 |
| 2 | 技能机制版本 | **warn** | 1,763 revision / 1,683 mechanism_break；revision_map 决策级验证 163,352/183,568=88.99%、槽位级 99.39% |
| 3 | 历史统计时间穿越 | **warn** | 全局 vs as-of pick/ban 漂移 4.56/5.69pp；91m 胜率 lag 安慰剂 AUC 0.802→0.512；as-of 特征 135,394 行、golden 覆盖 100% |
| 4 | 规则与合法性 | warn | 真实动作被判非法 168 次（0.09%）；TaskBuilder 静默换序会掩盖 |
| 5 | 下游数据血缘 | **warn** | 1,365/1,365 产物有 data_version（缺失率 0）；其中 1,337 个历史产物标为 `retro_untraceable` |

certified 门槛（**2/4**，verdict=`not_certified`）：① overall known ≥95%
（**pass**，127/133=95.49%）；② test 87/87 + break 132/132 + forward ≥90%
（**fail**，当前 82/87、125/132、119/124）；③ item0 转 pass（**pass**）；
④ 无 blocked/fail（**fail**，item1=blocked）。四个 warn 项不等于“接近认证”。

## 4. 关键裁决（已固化的口径）

1. **双 lag 分离**：revision `lag_days=0`（事实生效日语义，避免污染 `revision_pair`）；91m 类特征由 `feature_watermark` 独立约束 ≥2 天；`enactment_buffer_days` 独立记录（公告日≠赛场启用日）。安慰剂相对 base +1/+3/+7，方向翻转标 FRAGILE。
2. **三态上线语义**：known 按日期过滤 / unknown 默认保留候选池并标 degraded（防止黄金数据集变空、流水线死锁）/ quarantined 硬排除。`proxy_first_use_date` 只是上界，禁止当上线日。
3. **不删除历史**：候选池污染 98.3%，只能靠 degraded 标记 + 敏感性分析处理，不能删比赛。
4. **combo 版本化**：`revision_pair_key = "|".join(sorted([revA,revB]))`，跨 revision 禁止池化。
5. **上线日期冲突保护**：仅当 `launch_date > as_of 且 launch_date <= proxy_first_use` 才剔除；取证日期晚于真实使用的冲突不剔除、只标记（避免误伤历史决策）。

## 5. 旧实验怎么处理（不是全部作废）

- 原始比赛 BP 记录：**保留，永不改写**
- 已撤回结论（leak_audit 4 条）：登记终态，不重复撤回、不进新基线
- v29np 35.6% Top-3（845 共同配对；全量 880 为 35.5%）：标 STALLED，新口径重跑（P0）；
  该指标是 Top-15 union 受限 selector pool，不能与 A05 `full_legal_pool` 直接比较
- 英雄协同/克制：按 `revision_pair` 重算（P1）
- 价值模型/RL：先修环境与合法性再训练（P1/P2）
- 845 与 1,203 是两个不同盲测集（前者 2026-11 纯 OOS，后者 2026-10 时窗边缘），禁止混算

## 6. 当前限制与下一步

**当前不能产出主结论**：`dataset_quality=degraded`、certified gate **2/4**、
verdict=`not_certified`。上线日期门槛①已达成，但门槛②的 test/break 覆盖未满，
且审计项 1 仍 `blocked`。可用 golden 做 A/B 诊断与敏感性分析，但 C/D 主结论、
Benchmark F/G 必须等升级 certified。

**升级 certified 的前置条件**（按优先级）：
- P0：match 级赛事版本映射（当前 0/9,857；需赛事方版本公告或回放客户端 build 号）
- P0：补齐门槛②覆盖：test 2026-10 当前 82/87、mechanism_break 当前 125/132；
  forward 2026-11 当前 119/124=95.97% 已达数值门槛，但仍是 name-based 中等置信来源，
  需替换为 ID 级 BP 归档
- P1：继续查证剩余 6 位 unknown 上线日期；将 forward name-based 归档替换为 ID 级归档
- P1：下游使用 as-of 特征时显式声明 `lag_safe`；1,337 个 `retro_untraceable` 历史产物
  只可隔离诊断，不能当作 provenance 已解决

## 6.5 滚动流水线的可靠性强化（第二轮）

第二轮发现并修复了三个会让"滚动"名存实亡的真实缺陷：

1. **data_version 双口径**：manifest（ingest）与 golden（rolling）各算各的 hash，导致每次构建都不一致。已改为 rolling 读取 ingest 的权威 dv 注入 golden，任何后续构建自动一致（不再手工对齐）。回归测试 `test_golden_uses_injected_authoritative_data_version` 锁定。
2. **gate 误判 as-of 排除为隔离泄漏**：`quarantined_hero_in_pool` 曾对每一个"已知未上线被正确排除"的英雄误报硬阻断，使 publish 永远无法通过。已分离 `not_yet_live_hero_ids`（正常排除）与 `quarantined_hero_ids`（显式隔离），gate 只检查真正的隔离泄漏（quarantined ∩ legal_pool）。
3. **audit 调用签名不匹配**：rolling 传给 `run_audit` 的参数名与真实签名不符，触发虚假的 `audit_not_callable` 硬阻断。已补齐 `games_path`/`heroes_path`/`as_of_date` 真实参数。

端到端验证（第二轮当时，临时目录全量 publish，`python .tmp/verify_dv_rootfix.py`）：`status=published`、`gate=PASS`、golden.dv == manifest.dv、registry known=47、47 条上线日期保留。滚动四要素均有测试覆盖：dv 随输入变化、幂等 no-op、gate PASS、新版本不再中断。测试总数 **34 passed**。后续上线日期查证已把池内 known 提升到 **127/133**，上列 47 为第二轮当时快照。

## 7. 一个诚实的负结果

联网查证英雄上线日期从 v1 的 **47/133（35.3%）** 提升到 v2 的
**127/133（95.5%）**：来源为官网「新英雄上线表 / 英雄资料库」及经官网 40+ 条
交叉校验的媒体时间表；未用 games 反推、未用改动日期冒充、未猜版本。剩余 6 位
（廉颇、阿轲、白起、狄仁杰、姜子牙、后羿）只有“初始英雄”归类、无逐日首发日期，
诚实留空。上线日期门槛已达标，但 test/break 覆盖与赛事版本映射仍未达标，
因此最终状态仍是 **`degraded` / `not_certified`**，不能宣称“完美数据集”或通过认证。
