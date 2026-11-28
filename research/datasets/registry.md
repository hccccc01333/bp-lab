# 数据集登记簿

> 不同研究线使用不同数据集，**禁止跨线比较指标或混用切分**。
> 机器可读版本：[registry.json](registry.json)，含 SHA-256，用于检测误替换。

| 研究线 | 数据集 ID | 路径 | 单位 | 行数 | 有效性 |
| --- | --- | --- | --- | ---: | --- |
| game_level_bc_outcome | kpl_games_v1 | `data/processed/games.parquet` | game | 9,857 | unfiltered baseline |
| game_level_bc_outcome;research_lab_v1 | rework_tier_b | `data/processed/hero_reworks/games_valid_tier_b.parquet` | game | 2,450 | strict hero-level rework filter (90 events / 69 heroes) |
| game_level_bc_outcome | rework_tier_a | `data/processed/hero_reworks/games_valid_tier_a.parquet` | game | 500 | broad filter (171 events / 96 heroes); only 500 games |
| game_level_bc_outcome | rework_hero_b | `data/processed/hero_reworks/games_hero_b.parquet` | game | 9,857 | LEGACY=0 placeholders; requires DraftState.skip support |
| game_level_bc_outcome | rework_soft_b | `data/processed/hero_reworks/games_soft_b.parquet` | game | 9,857 | has sample_weight column; requires --weighted |
| game_level_bc_outcome | rework_hero_soft_b | `data/processed/hero_reworks/games_hero_soft_b.parquet` | game | 9,857 | LEGACY + sample_weight |
| game_level_bc_outcome | rework_global | `data/processed/hero_reworks/games_global.parquet` | game | 1,875 | global cutoff 2025-09-25 (V10x->V11x) |
| game_level_bc_outcome | rework_global_strict_b | `data/processed/hero_reworks/games_global_strict_b.parquet` | game | 1,859 | global cutoff + hero strict |
| game_level_bc_outcome | rework_global_hero_soft | `data/processed/hero_reworks/games_global_hero_soft_b.parquet` | game | 1,875 | global cutoff + LEGACY + weights |
| versioning_asof | bp_decision_asof_v1 | `data/processed/versioning/bp_decision_asof.parquet` | decision | 183,568 | degraded (audit 1 pass/1 blocked/4 warn; gate 2/4); 127/133 launch dates |
| versioning_asof | asof_hero_features_v1 | `data/processed/versioning/asof_hero_features.parquet` | watermark x hero | 135,394 | 100% golden watermark coverage, 0 future-game leaks |
| auxiliary | kpl_series_v1 | `data/processed/series.parquet` | series | 2,892 | series-level auxiliary table |
| auxiliary | kpl_heroes_v1 | `data/processed/heroes.parquet` | hero | 133 | 133 heroes; pick/ban rates are all-history (as-of leak) |
| auxiliary | tianyuan_snapshot_20261119 | `data/processed/tianyuan/2026-11-19/summary.csv` | hero-snapshot | 134 | 134 heroes; 30 CSV tables in same dir |

## 强制规则

1. 每个实验配置必须声明 `dataset_id` 与 `split_protocol`；不声明视为无效实验。
2. game-level（9,857 局）与 decision-level（183,448 步）不可互算指标或行数。
3. BC 2026 留出、Research Lab V1 的 2026-09/10/11、outcome 的 calib/test 是三套不同切分，Top-1/3 不可横向比较。
4. `sample_weight` 只存在于 soft 变体，训练时必须显式开启 `--weighted`；LEGACY=0 只存在于 hero 变体，需要 `DraftState.skip()` 支持。
5. `bp_decision_asof_v1` 当前 `degraded`、审计 0/4 达标，仅可做诊断/敏感性分析，不得据此出主结论。
6. 天元之弈快照是特征来源，不是 BP 训练样本；引用数据请注明出处。

重建登记簿：`python scripts/build_dataset_registry.py`（任何数据集改动后都要重跑）。
