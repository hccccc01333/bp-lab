# 黄金数据集认证进度（2026-11-21）

## 结论

`bp_decision_asof_v1` 仍为 **degraded**，审计 verdict = `blocked`：6 项中 1 项 pass（上线日期）、4 项 warn、1 项 blocked（赛事版本映射）。certified 门槛从 **0/4 提升到 2/4**（①上线日期覆盖率、③item0 状态已达标），机器可读 verdict 为 **`not_certified`**。剩余的 ②（test/break 覆盖子集）与 ④（item1 无权威映射）无法在不违反证据标准的情况下本地解决，因此**不宣称通过认证**。

## 本轮实际修复

| 审计项 | 修复前 | 修复后 | 依据 |
|---|---|---|---|
| 2 技能机制版本 | blocked | warn | golden 的 `revision_map` 与 `hero_revision.valid_from/valid_to` 一致性实测：槽位级 99.39%、决策级 88.99%；审计改为数据驱动判定 |
| 3 历史统计时间穿越 | fail | warn | 新建 `data/processed/versioning/asof_hero_features.parquet`：135,394 行、1,018 个 watermark、golden 覆盖率 100%、未来比赛泄漏 0；lag_safe watermark 386 个 |
| 5 下游数据血缘 | fail | warn | 当前扫描 1,365 个产物，其中 1,337 个历史产物写入 retro sidecar（`data_version: untraceable`、`lineage_status: retro_untraceable`），缺失率 99.52% → 0；这些产物被明确标记为不可追溯、隔离使用 |

新增脚本：`scripts/build_asof_features.py`、`scripts/backfill_data_version_lineage.py`；审计模块改为接受统一 sidecar 并对 as-of/revision 做实测判定。

## 仍未解除的阻塞

1. **上线日期门槛②未达标**：127/133 覆盖率已达标（gate①），但 gate② 要求 test 2026-10 = 87/87、mechanism_break 英雄 = 132/132，实测 82/87 与 125/132。剩余 6 位英雄（廉颇、阿轲、白起、狄仁杰、姜子牙、后羿）在媒体表中只被归为"初始英雄"、无逐日首发日期，其中几位恰好落在 test/break 子集。按规则不能用"初始英雄"归类、重塑日期或对局首次出现反推，因此留空。详见 [hero_launch_date_research_v2.md](hero_launch_date_research_v2.md)。
2. **审计项 1：赛事版本映射**。当前 0/9,857 局有 match 级权威版本。本地所有 `patch_events` 都是英雄客户端调整事件（无 match_id），`patch_calendar` 只覆盖 4,586 局且是日期推断，`hero_version_changes` 是英雄级 Vxx 标签。审计契约明确禁止用比赛日期或赛季号推断赛事版本。**需要赛事方版本公告或回放客户端 build 号的 match_id 级映射表**，当前没有该数据源；联网检索工具本轮不可用（API 402）。未创建任何占位映射。

## 判定

在门槛②与审计项 1 解除前：

- golden 数据只能用于 A/B 诊断与敏感性分析，不能作为主结论依据
- 不得把「4 项 warn」表述为「接近认证」；当前仅剩 item1 一项 blocked，但门槛②也未达标
- 任何使用 as-of 特征的下游实验必须声明 `lag_safe` 过滤口径
