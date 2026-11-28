# Version Integrity Audit -- 量化审计报告

- 生成时间（UTC）：2026-11-21T06:07:29.541503+00:00
- 审计截止：2026-10-27
- 审计局数：9,857
- 契约版本：v1.2
- 数据集质量：**degraded**（degraded 只允许诊断，禁止支撑主结论）
- 总体裁决：**BLOCKED** —— 在 P0 项修复前不可认证，不得启动新模型训练作为主结论依据
- certified gate：**2/4**；verdict：**`not_certified`**（①上线日期覆盖率、③item0 状态已 pass）
- 状态同步：2026-11-21 P0 仅同步本说明与 [audit.json](audit.json) 的 item 记录；原始 JSON 未改写

## 1. 六项审计总览

| # | 检查项 | 状态 | 核心数字 |
|---:|---|:---:|---|
| 0 | 英雄身份与上线时间 | **pass** | 独立 first_seen 127/133；代理疑似 9,692/9,857 局（98.33%），均值 20.08/局 |
| 1 | 赛事版本映射 | **blocked** | 已验证赛事版本 0/9,857；无任何日历覆盖 5,271 局（53.47%） |
| 2 | 技能机制版本 | **warn** | 静态过滤 stale 7,407 局 / 24,978 槽；revision_map 决策级验证 163,352/183,568（88.99%）、槽位级 99.39% |
| 3 | 历史统计时间穿越 | **warn** | 全局 rate 漂移 4.56pp/5.69pp；安慰剂 AUC 0.802->0.512；撤回 4 条结论 |
| 4 | 规则与合法性 | **warn** | 184,012 手中 168 次真实动作被判非法（0.0913%），涉及 63 局 |
| 5 | 下游数据血缘 | **warn** | 0 个产物无 data_version |

## 2. 逐项量化明细

### 2.0 英雄身份与上线时间 — `pass`

| 指标 | 数值 |
|---|---:|
| independent_first_seen_source | True |
| first_seen_improvement | 127/133 independent first-seen dates (95.5%) |
| first_seen_known | 127 |
| first_seen_unverified | 6 |
| first_seen_quarantined | 0 |
| dataset_quality | degraded |
| hero_pool_size | 133 |
| proxy_first_use_heroes | 133 |
| proxy_suspected_games | 9692 |
| proxy_suspected_game_rate | 0.9833 |
| proxy_suspected_hero_slots | 197923 |
| proxy_mean_suspected_per_game | 20.0790 |
| proxy_max_suspected_in_one_game | 86 |
| proxy_suspected_decisions | 181004 |
| proxy_mean_by_year | {"2020": 46.32, "2021": 30.6, "2022": 25.17, "2023": 20.0, "2024": 13.11, "2025": 7.94, "2026": 3.03} |
| proxy_first_use_year_counts | {"2020": 97, "2021": 9, "2022": 3, "2023": 5, "2024": 9, "2025": 5, "2026": 5} |
| self_referential_first_year_check_games | 0 |
| self_referential_first_year_is_valid_evidence | False |
| true_future_hero_picks_or_bans | — |

证据：
- data/processed/heroes.parquet:first_year 由 build_dataset.load_heroes() 从 games 反推；用它自查得到 0 局是同义反复，不构成通过证据
- data/external/hero_launch_dates/hero_launch_dates.csv: 128 行独立查证上线日期，confidence 0.5~0.8，127 个落在 133 英雄池内（95.5%）
- 来源：官网新英雄上线表/资料库 + 经官网 40+ 条交叉校验的媒体时间表；hero_registry 已回写 first_seen / first_seen_source / confidence / status
- .tmp/quantify_candidate_pool_contamination.py（交叉核查）：9,692/9,857 局、均值 20.08、最大 86
- reports/version_integrity/suspected_future_heroes.csv（契约 v1.2）

修复建议：
- 已完成：独立上线日期从 47 提升到 **127/133（95.5%）** 并回写 `hero_registry.parquet`；item0 已转 `pass`
- P1：继续查证剩余 6 位 unknown（廉颇、阿轲、白起、狄仁杰、姜子牙、后羿）；不得用重塑日、改动日或 games 首次出现冒充上线日
- P0：当前 degraded 数据只允许诊断，禁止进入主结论；按 schema.unverified_hero_ids() 与 schema.low_confidence_buffer_decisions() 生成隔离清单
- P1：把 proxy_first_use_date 仅作为上界写入敏感性分析，禁止当作上线日期硬排除比赛

### 2.1 赛事版本映射 — `blocked`

| 指标 | 数值 |
|---|---:|
| games | 9857 |
| authoritative_patch_event_rows | 3647 |
| patch_events_quarantined_or_unknown_date_rows | 2 |
| patch_events_has_match_id_link | False |
| event_version_mapping_is_match_level | False |
| games_with_verified_event_version | 0 |
| games_missing_exact_event_version | 9857 |
| missing_exact_event_version_rate | 1.0000 |
| fallback_patch_count | 35 |
| fallback_first_patch | 2024-01-04 |
| fallback_last_patch | 2026-10-29 |
| games_with_date_inferred_patch | 4586 |
| games_without_any_patch_coverage | 5271 |
| date_coverage_rate | 0.4653 |
| hero_client_version_labels | 49 |
| event_version_equals_client_version_verified | False |

按年份：

| 年份 | games | date_covered | no_date_coverage | missing_exact_event_version |
|---|---:|---:|---:|---:|
| 2020 | 1237 | 0 | 1237 | 1237 |
| 2021 | 1534 | 0 | 1534 | 1534 |
| 2022 | 1259 | 0 | 1259 | 1259 |
| 2023 | 1241 | 0 | 1241 | 1241 |
| 2024 | 1550 | 1550 | 0 | 1550 |
| 2025 | 1557 | 1557 | 0 | 1557 |
| 2026 | 1479 | 1479 | 0 | 1479 |

证据：
- data/processed/versioning/patch_events.parquet: 3,647 行（tianyuan 2,114 / camp 1,533），为英雄客户端调整事件，无 match_id，不能充当赛事版本映射
- reports/patch_calendar.json: 35 个正式服 patch，2024-01-04 ~ 2026-10-29
- data/processed/hero_version_changes.parquet: 49 个 Vxx 客户端版本标签（英雄级，非赛事级）
- data/processed/tianyuan/2026-11-19/versions.csv: 仅 3 个版本段（2026-10-22 起）
- reports/leak_audit.md: 第三方日期标签不可直接信任，需用真实结果反向校准

修复建议：
- P0: 建立 match_id -> event_version 的权威映射，字段 patch_events.event_id/source/source_id/version_label/effective_date/date_precision/evidence/content_hash；禁止用比赛日期或赛季号推断
- P0: pre-2024 的 5,271 局（53.47%）无任何 patch 日历覆盖，先标 quarantined；2024+ 的 4,586 局仅 date-inferred，同样不能声称准确赛事版本
- P1: 明确 KPL 赛事实际版本 ≠ 当天正式服版本；需赛事方版本公告或回放客户端 build 号确认

### 2.2 技能机制版本 — `warn`

| 指标 | 数值 |
|---|---:|
| revision_table_rows | 1763 |
| mechanism_break_revisions | 1683 |
| rework_class_revisions | 99 |
| revision_heroes | 134 |
| games_with_any_later_revision_break | 9855 |
| hero_slots_with_any_later_revision_break | 155361 |
| fallback_major_events | 90 |
| fallback_heroes_with_change | 69 |
| games_with_pre_break_mechanism | 7407 |
| games_with_pre_break_mechanism_rate | 0.7514 |
| stale_hero_slots | 24978 |
| decisions_with_verified_revision_map | 163352 |
| golden_decisions_total | 183568 |
| revision_map_slot_verification_rate | 0.9939 |
| revision_map_decision_verification_rate | 0.8899 |
| feature_snapshot_events_evaluated | 21 |
| feature_snapshot_events_unchanged_on_break | 0 |

按年份：

| 年份 | games | stale_games | stale_slots |
|---|---:|---:|---:|
| 2020 | 1237 | 1237 | 6456 |
| 2021 | 1534 | 1529 | 6034 |
| 2022 | 1259 | 1257 | 4572 |
| 2023 | 1241 | 1224 | 2987 |
| 2024 | 1550 | 1495 | 3869 |
| 2025 | 1557 | 658 | 1053 |
| 2026 | 1479 | 7 | 7 |

证据：
- data/processed/hero_reworks/impact_report.txt: tier_b 90 events / 69 heroes, 7,407/9,857 games dropped, 24,978 stale hero-slots, retained 2,450 (24.9%)
- src/kplbp/data/hero_reworks.py: 一次性静态过滤，valid_from 只从最后一次 major date 推导
- data/processed/hero_version_features.npz: 逐日英雄特征缓存（dates/hero_ids/features）

修复建议：
- 已完成：生成 `hero_revision.parquet`，并在 `bp_decision_asof.revision_map` 记录逐决策 revision；实测槽位级 99.39%、决策级 88.99%
- P1：复核剩余 20,216 个决策级未验证映射（183,568 − 163,352），不得把 88.99% 表述为 100%
- P2：对重做日前后做特征差分回归，确认 hero_version_features 的快照是否在 mechanism_break 处真正切换

### 2.3 历史统计时间穿越 — `warn`

| 指标 | 数值 |
|---|---:|
| games | 9857 |
| bp_decisions | 184304 |
| global_meta_table_source | src/kplbp/data/build_dataset.py:259-316 load_heroes() 使用全量 games |
| hero_game_observations | 184160 |
| mean_abs_pick_rate_drift | 0.0456 |
| mean_abs_ban_rate_drift | 0.0569 |
| p95_abs_pick_rate_drift | 0.1538 |
| fraction_obs_drift_gt_0.02 | 0.5918 |
| placebo_knife_edge_detected | True |
| withdrawn_conclusions_in_leak_audit | 4 |
| asof_feature_rebuilt | True |
| asof_feature_rows | 135394 |
| asof_feature_golden_coverage | 1.0000 |

全局 meta 漂移按年份：

| 年份 | 观测数 | 平均绝对漂移 | >0.02 占比 |
|---|---:|---:|---:|
| 2020 | 22,120 | 0.11430 | 0.8532 |
| 2021 | 27,593 | 0.07845 | 0.7840 |
| 2022 | 22,656 | 0.06324 | 0.7723 |
| 2023 | 22,329 | 0.04827 | 0.6899 |
| 2024 | 28,760 | 0.03825 | 0.5821 |
| 2025 | 31,137 | 0.02463 | 0.4597 |
| 2026 | 29,565 | 0.00990 | 0.1531 |

安慰剂检验（91m 赛事快照，预测 blue_win）：

| lag(天) | 信号 | n | corr | AUC |
|---:|---|---:|---:|---:|
| 0 | win_rate | 6,469 | +0.4857 | 0.8018 |
| 0 | presence | 6,471 | +0.0552 | 0.5328 |
| 1 | win_rate | 6,469 | +0.0099 | 0.5124 |
| 1 | presence | 6,470 | +0.0578 | 0.5320 |
| 3 | win_rate | 6,469 | +0.0210 | 0.5161 |
| 3 | presence | 6,469 | +0.0590 | 0.5318 |
| 7 | win_rate | 6,469 | +0.0203 | 0.5147 |
| 7 | presence | 6,470 | +0.0535 | 0.5291 |

证据：
- src/kplbp/data/build_dataset.py:259-316 -- pick_rate/ban_rate 由全量 9,857 局计算，再由 HeroTable.from_frame() 注入每个决策（确定性全局泄漏）
- reports/leak_audit.md -- 91m 赛事胜率 lag=0 AUC 0.808，lag=1 AUC 0.497，已撤回 4 条结论
- data/processed/91m/hero_daily.parquet -- bracket='赛事' 日快照，用于本检查独立复现 lag 0/1/3/7
- research/evaluation/leakage_audit.py -- 决策任务级快照滞后审计（只读复用，未修改）

修复建议：
- 已完成：以 `feature_watermark` 重建 `asof_hero_features.parquet`（135,394 行），golden 覆盖 100%、水位越界 0；禁止把 heroes.parquet 的全量 pick/ban rate 当作 as-of 特征
- P0：所有 as-of 特征强制 lag>=2 并做 lag=0/1/3/7 安慰剂；出现刀刃衰减即判泄漏并隔离下游结论
- 已完成：`leak_audit.md` 标记的 4 条结论已撤回；依赖 91m 赛事胜率的实验与报告仍需按新口径重跑

### 2.4 规则与合法性 — `warn`

| 指标 | 数值 |
|---|---:|
| games | 9857 |
| games_skipped_unsupported_ban_count_or_picks | 11 |
| ban_count_distribution | {"0": 3, "3": 8, "4": 6383, "5": 3463} |
| bo_distribution | {"3": 473, "5": 7484, "7": 1879, "9": 21} |
| steps_replayed | 184012 |
| real_actions_judged_illegal | 168 |
| illegal_rate | 0.0009 |
| games_with_at_least_one_illegal | 63 |
| reason_counts | {"cross_game_opp_ban": 78, "short_queue": 21, "cross_game_own_pick": 90} |
| illegal_by_year | {"2020": 1, "2021": 12, "2022": 96, "2024": 3, "2025": 30, "2026": 26} |

证据：
- src/kplbp/bench/tasks.py:383-394 -- TaskBuilder 在 expert 非法时静默换序，会掩盖真实选择被判非法的次数（本项使用不换序的只读回放）
- scripts/audit_ban_pool_rule.py / reports/ban_pool_rule_audit.json -- 独立交叉验证，违规 ban 31 条
- scripts/audit_true_sequence.py -- 归档 list order 与官方 bp_list 的偏差仅限同队双选块

修复建议：
- P1: 对齐 legal_hero_ids 与历史赛制：4-ban/5-ban 模板、跨局 fearless、跨局 ban 池、game7 盲选；bp_decision_asof.legal_hero_ids/expert_action 必须逐手可复核
- P1: 禁止在 TaskBuilder 中静默换序；被规则引擎判非法的真实动作进入 quarantine 并单独统计，避免标签被悄悄改写
- P2: 复核 63 局 168 次非法动作，确认是记录噪声还是规则版本差异（不同赛制）

### 2.5 下游数据血缘 — `warn`

| 指标 | 数值 |
|---|---:|
| artifacts_scanned | 1365 |
| retro_untraceable_artifacts | 1337 |
| artifacts_with_data_version | 1365 |
| artifacts_missing_data_version | 0 |
| missing_rate | 0.0000 |
| by_group | {"data/models": {"total": 16, "with_data_version": 16, "missing": 0}, "data/processed/npz": {"total": 8, "with_data_version": 8, "missing": 0}, "reports": {"tot |
| high_value_artifacts_total | 408 |
| high_value_artifacts_missing_data_version | 0 |
| build_manifest_present | True |
| build_manifest_records_data_version | True |
| examples_without_data_version | [] |
| scope | data/models(排除第三方Qwen3-0.6B)、runs 的 checkpoint/特征/结果文件、reports 的结果表、data/processed/*.npz |

证据：
- 1,365 个受扫描产物均有 `data_version` 旁车/字段，缺失率 0.00%
- 其中 **1,337 个历史产物**标为 `data_version: untraceable` / `lineage_status: retro_untraceable`；
  “有字段”不等于“来源已追溯”
- `data/processed/versioning/build_manifest.json` 记录权威 data_version 与 table_data_version，
  `verify_manifest` 零错误

修复建议：
- 已完成：历史产物补写 retro sidecar，缺失率从 99.52% 降至 0；无法追溯的来源统一标 `untraceable`
- P1：在 CI 中加血缘 gate：缺少 data_version 的产物禁止进入 runs/ 与 reports/ 的主结果目录
- P1：`retro_untraceable` 产物继续隔离诊断；只有重新建立来源映射后才能声明 provenance 已解决

## 3. 重做前后预测偏差（Top-1 / Top-3）

状态：`blocked`。现有 top1/top3 均为整体或按阶段聚合；没有 decision_id/as_of_date/revision_id 级预测，无法把重做前数据的影响与机制断点对齐

- 按决策预测产物：0
- 有前后对比的机制断点：0
- 找到的整体 Top-1/Top-3 报告：6（均未按 break 切分）
- 需要的字段：bp_decision_asof.decision_id, bp_decision_asof.as_of_date, bp_decision_asof.revision_map, hero_revision.mechanism_break, artifact.data_version, prediction.top1_hit / top3_hit

## 4. 每赛季明细

| 赛季 | 局数 | 决策数 | 缺准确版本 | 无日历覆盖 | 疑似未来英雄局 | 疑似槽位 | 旧机制局 | 旧机制槽 | 规则判非法动作 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2020/20200001 | 538 | 9,684 | 538 | 538 | 538 | 30,009 | 538 | 2,592 | 0 |
| 2020/20200002 | 69 | 1,242 | 69 | 69 | 69 | 2,908 | 69 | 373 | 0 |
| 2020/20200003 | 109 | 1,962 | 109 | 109 | 109 | 4,578 | 109 | 557 | 0 |
| 2020/20200004 | 521 | 9,376 | 521 | 521 | 521 | 19,808 | 521 | 2,934 | 1 |
| 2021/20200005 | 83 | 1,494 | 83 | 83 | 83 | 2,988 | 82 | 407 | 0 |
| 2021/20210003 | 224 | 4,026 | 224 | 224 | 224 | 6,496 | 224 | 884 | 0 |
| 2021/20210004 | 566 | 10,176 | 566 | 566 | 566 | 15,880 | 564 | 2,242 | 2 |
| 2021/20210005 | 9 | 162 | 9 | 9 | 9 | 243 | 9 | 30 | 0 |
| 2021/202100201 | 517 | 9,305 | 517 | 517 | 517 | 16,615 | 515 | 1,943 | 10 |
| 2021/20210021 | 135 | 2,430 | 135 | 135 | 135 | 4,725 | 135 | 528 | 0 |
| 2022/20210005 | 63 | 1,134 | 63 | 63 | 63 | 1,701 | 63 | 222 | 0 |
| 2022/20220001 | 552 | 9,930 | 552 | 552 | 552 | 14,293 | 551 | 2,191 | 0 |
| 2022/20220002 | 566 | 10,188 | 566 | 566 | 566 | 13,822 | 565 | 1,919 | 0 |
| 2022/20220003 | 78 | 1,404 | 78 | 78 | 78 | 1,872 | 78 | 240 | 96 |
| 2023/20230001 | 569 | 10,236 | 569 | 569 | 569 | 11,879 | 556 | 1,192 | 0 |
| 2023/20230002 | 558 | 10,042 | 558 | 558 | 558 | 10,770 | 555 | 1,540 | 0 |
| 2023/20230003 | 114 | 2,051 | 114 | 114 | 114 | 2,166 | 113 | 255 | 0 |
| 2024/20240001 | 549 | 9,882 | 549 | 0 | 549 | 8,645 | 526 | 1,265 | 0 |
| 2024/20240002 | 570 | 10,258 | 570 | 0 | 570 | 7,260 | 563 | 1,572 | 0 |
| 2024/20240003 | 235 | 4,700 | 235 | 0 | 235 | 2,458 | 228 | 656 | 0 |
| 2024/20240004 | 196 | 3,920 | 196 | 0 | 196 | 1,960 | 178 | 376 | 3 |
| 2025/20240004 | 30 | 600 | 30 | 0 | 30 | 300 | 29 | 53 | 0 |
| 2025/20250001 | 572 | 11,439 | 572 | 0 | 572 | 5,609 | 515 | 876 | 0 |
| 2025/20250002 | 559 | 11,179 | 559 | 0 | 559 | 4,226 | 105 | 115 | 0 |
| 2025/20250003 | 233 | 4,659 | 233 | 0 | 233 | 1,398 | 7 | 7 | 0 |
| 2025/20250004 | 163 | 3,260 | 163 | 0 | 163 | 830 | 2 | 2 | 30 |
| 2026/20250004 | 5 | 100 | 5 | 0 | 5 | 25 | 1 | 1 | 0 |
| 2026/20260001 | 569 | 11,380 | 569 | 0 | 569 | 2,685 | 6 | 6 | 0 |
| 2026/20260002 | 183 | 3,649 | 183 | 0 | 183 | 549 | 0 | 0 | 26 |
| 2026/20260003 | 557 | 11,136 | 557 | 0 | 557 | 1,225 | 0 | 0 | 0 |
| 2026/20260004 | 165 | 3,300 | 165 | 0 | 0 | 0 | 0 | 0 | 0 |

## 5. certified 升级条件与当前达成度

已锁定门槛（裁决）：**当前 2/4 达标，结论 not_certified**。数据集质量仍为 degraded。

> item0 的独立上线日期 known 已从 **0 提升到 127/133（95.49%）**，门槛①与③均已 pass；
> 但门槛②（test/break 覆盖）与④（item1 blocked）仍未达标，最终 verdict 为 **`not_certified`**。

| # | 门槛 | 阈值（已锁定） | 当前实测 | 达成 |
|---:|---|---|---|:---:|
| 1 | first_seen 已知且 confidence>=0.5 的英雄占比 | 已锁定 >=95%（99.2% 的英雄有 mechanism_break，原建议 80% 与门槛②不一致） | 127/133 = 95.49% | **pass** |
| 2 | test/forward 出场英雄与 mechanism_break 英雄覆盖 | 已锁定 test 2026-10 = 87/87 (100%)、mechanism_break 英雄 = 132/132 (100%)、forward 2026-11 >=90% | test 2026-10: 82/87 = 94.25%; break 英雄: 125/132 = 94.70%; forward 2026-11: 119/124 = 95.97% | **fail** |
| 3 | 审计项 0 由 blocked 转 pass | item0.status == pass | item0.status = pass | **pass** |
| 4 | 审计项 1-5 无 blocked/fail | item1..item5 全部为 pass/warn | blocked/fail 项：item1=blocked | **fail** |

- 门槛②子项实测：test 2026-10: 82/87 = 94.25%; break 英雄: 125/132 = 94.70%; forward 2026-11: 119/124 = 95.97%。test 2026-10 与 break 英雄分母可计算；**forward 2026-11 分母可取**：来源 `reports\bo7_blind_states_oos.json`（8 系列赛 / 44 局 / 880 行，2026-11-01..2026-11-08；`availableHeroes` 为截断的 Python list 字符串，用 `'name':\s*'([^']*)'` 正则提取），提取 124 个英雄名、124 个映射到 hero_id、0 未映射，覆盖 133 英雄池的 93.23%。该来源为 name-based、置信度中等，未来必须替换为 ID 级 BP 归档。
- 门槛④：`blocked/fail 项：item1=blocked`；item5 产物缺 data_version 比例 0.00%，但 1,337 个历史产物为 `retro_untraceable`。
- known 来源：hero_registry.parquet（registry 内 known=127；爬虫清单声称 known=0）。
- 未覆盖英雄写入 `unverified_first_seen.csv`，默认保留候选池，只审计不硬排除；degraded 数据禁止支撑主结论。

## 6. 待确定 / 隔离清单

| 原因 | 局数 | 样例 battle_id | 处理 |
|---|---:|---|---|
| 赛事版本未验证（全部比赛） | 9857 | 420282881_13_1584526067, 420282881_14_1584528085, 420282881_15_1584530330 | quarantined for main conclusions; diagnostic use only |
| 候选池含疑似未来英雄（proxy_first_use_date 上界，三态 unknown） | 9692 | 420282881_13_1584526067, 420282881_14_1584528085, 420282881_15_1584530330 | degraded，保留候选池但禁止认证 |
| 英雄机制在比赛之后才发生重做（tier_b 静态口径） | 7407 | 420282881_13_1584526067, 420282881_14_1584528085, 420282881_15_1584530330 | 隔离或按 revision_map 重建特征 |
| 真实动作被规则引擎判非法 | 63 | 35193345_32_1603875868, 35193345_4_1619082317, 656015873_1_1619698018 | 逐手复核，不静默换序 |
| leak_audit.md 已撤回结论 | — | — | 从主结论中移除并重跑相关实验 |

## 7. 修复优先级

| 优先级 | 动作 | 对应数据契约字段 | 影响规模 |
|:---:|---|---|---|
| P0 | 权威赛事版本映射（解除 item1 blocked） | `patch_events.event_id / source_id / version_label / effective_date / date_precision / evidence / content_hash` | 9,857 局无一具备已验证赛事版本；其中 5,271 局连日期日历都无覆盖 |
| P0 | 补齐 certified 门槛②的 test/break 覆盖 | `first_seen_status` / `mechanism_break` / ID 级 forward BP 归档 | test 82/87；break 125/132；forward 119/124 已达数值门槛但为 name-based 中等置信来源 |
| P1 | 继续查证 6 位 unknown 上线日期 | `hero_registry.first_seen / source / evidence / first_seen_status` | 127/133 已达门槛①；剩余 6 位留空，不得用代理日期 |
| P1 | as-of 特征下游采用与 `lag_safe` 声明 | `bp_decision_asof.feature_watermark / as_of_ts / split；build_manifest.data_version` | as-of 表 135,394 行、golden 覆盖 100%；4 条结论已撤回 |
| P1 | 血缘 gate 与 `retro_untraceable` 隔离 | `build_manifest.data_version / built_at / source_files / watermark / row_counts / contract_version` | 缺失率 0；1,337 个历史产物仍不可追溯 |
| P1 | 英雄 revision 映射收尾（item2 warn） | `hero_revision.revision_id / mechanism_break / valid_from / valid_to / first_change_id；bp_decision_asof.revision_map` | 槽位级 99.39%、决策级 88.99%；剩余 20,216 个决策级映射待复核 |
| P1 | 规则引擎对齐与非法动作隔离（item4 warn） | `bp_decision_asof.legal_hero_ids / expert_action / as_of_ts` | 63 局 / 168 次真实动作被判非法 |
| P1 | 重做前后预测偏差评估（blocked） | `bp_decision_asof.decision_id, bp_decision_asof.as_of_date, bp_decision_asof.revision_map, hero_revision.mechanism_break, artifact.data_version, prediction.top1_hit / top3_hit` | 0 个按决策预测产物；需按 mechanism_break 分段重算 |

## 8. 交叉验证与边界

- **leak_audit_md**：91m 赛事胜率 lag=0 AUC 0.808 -> lag=1 AUC 0.497；4 条结论撤回
- **ban_pool_rule_audit_json**：team1/team2 口径 31/26,160 ban 命中对手已用（0.12%）
- **hero_reworks_impact_report**：tier_b 保留 2,450/9,857 (24.9%)，24,978 stale hero-slots
- **note**：只读复用现有脚本与报告结论，未修改任何既有文件

> 边界：本轮审计已读取 `data/processed/versioning/*.parquet` 与 golden/manifest；
> `heroes.parquet.first_year` 自证（0 局）仍被明确排除为证据。
> 本说明仅同步 md 状态，未修改原始审计 JSON 或历史数据。
