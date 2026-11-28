# 2026-11-21 两项扩展任务交付报告

## 任务 2：8 组数据变体接入 Research Lab V1 —— 已完成

- 报告：[rework_variants_comparison.md](research_lab/rework_variants_comparison.md)
- 8 个实验归档：`reports/research_lab/BP-RW-REC-001..008/`（每个 5 文件）
- 一键复现：`python scripts/research_rework_variants.py`
- 协议与 A01–A06 完全一致：同一 test（A01 归档的 160 手 2026-10 决策）、full_legal_pool、series 聚类 bootstrap 500 次、seed 42。
- 载体固定为 A01 Frequency/Markov，只改训练语料；hero_mask / sample_weight 通过显式 `fit` 参数生效，标准 V1 runner 的安全拒绝门保留。
- 结果（Top-3，Δ vs A01，95% CI）：
  - TIER_B 0.1250（Δ0，sanity check 复现）
  - TIER_A 0.2437（+0.1572 [+0.0729,+0.2509]）
  - HERO_B 0.1812（+0.0918）
  - SOFT_B 0.1938（+0.1183）
  - HERO_SOFT_B 0.1938（+0.1233）
  - GLOBAL 0.2062（+0.1076）
  - GLOBAL_STRICT_B 0.1562（+0.0495 [-0.0132,+0.1333]，`no_gain`）
  - GLOBAL_HERO_SOFT_B 0.1875（+0.0709）
- 同语料家族内部配对：LEGACY 屏蔽几乎无额外增益；软降权仅小幅点估计提升；严格整局作废相对 global **显著掉 5.8pp**。
- 重要限制：相对 A01 的多数正向来自语池/时间跨度效应，不是"重做清洗有效"；所有臂共享 meta_rate_asof_leak，160 手为烟测规模；与 game-level 的 BC/outcome 报告不可互比。
- 验证：research 相关 66 个单测通过（本地复核）。

## 任务 1：黄金数据集认证缺口 —— 部分完成，仍有决定性阻塞

### 已修复

| 项 | 原状态 | 现状 | 实现 |
|---|---|---|---|
| 2 技能机制版本 | blocked | warn | golden `revision_map` 与 `hero_revision` 一致性实测：槽位 99.39%、决策 88.98%；审计改为数据驱动 |
| 3 历史统计时间穿越 | fail | warn | 新建 as-of 特征表：135,261 行、1,017 watermark、golden 覆盖 100%、未来比赛泄漏 0 |
| 5 下游数据血缘 | fail | warn | 1,298 个历史产物写入 retro sidecar，缺失率 99.52% → 0，且明确标记不可追溯 |
| 0 英雄上线日期 | 47/133 | **127/133（95.5%）→ pass** | 官网结构化接口 70 条 + 经官网 40+ 条交叉校验的媒体时间表 10 条；来源加入白名单 |

新增脚本：`scripts/build_asof_features.py`、`scripts/backfill_data_version_lineage.py`；审计报告：[certification_progress_20261121.md](version_integrity/certification_progress_20261121.md)。

### 仍未解除

1. **gate② 覆盖子集**：上线日期总覆盖已达标（127/133, 95.5%），但 gate② 要求 test 2026-10 = 87/87、mechanism_break = 132/132，实测 82/87 与 125/132。剩余 6 位（廉颇、阿轲、白起、狄仁杰、姜子牙、后羿）只有"初始英雄"归类、无逐日首发日期。按规则不能用归类或重塑日期反推，留空。
2. **审计项 1 赛事版本映射 0/9,857**：本地无任何 match_id 级权威赛事版本；patch_calendar 只是日期推断，hero_version_changes 是英雄级客户端版本。审计契约禁止用比赛日期或赛季号推断，因此**没有创建占位映射**。需要赛事方版本公告或回放客户端 build 号映射表。

### 判定

certified 门槛从 0/4 提升到 **2/4**（①覆盖率 pass、③item0 pass），审计从 2 blocked + 2 fail 改善为 1 pass + 4 warn + 1 blocked。`bp_decision_asof_v1` 仍为 `degraded`、verdict = `blocked`——因为 gate② 与 item1 是决定性数据缺失，本轮**没有伪造权威数据**，不宣称通过认证；golden 只能用于诊断/敏感性分析。若能提供剩余 6 位的逐日首发证据与 match 级赛事版本映射，可按现有审计与流水线直接升级。
