# 英雄重做 / 大改动后的历史 BP 过滤

> 本文件里的所有变体都属于研究线 `game_level_bc_outcome`，登记在
> [数据集登记簿](../research/datasets/registry.md)。不同研究线（Research Lab V1、
> versioning as-of）使用不同的数据集与切分，**禁止混用或跨线比较指标**。

数据源：天元之弈数据站的英雄调整历史（`data/processed/tianyuan/2026-11-19/adjustments.csv`
与 `adjustment_details.csv`，3,644 条记录，2015-10 至 2026-11）。

## 规则

对每局比赛，取出 10 个 picks + 7 个 bans 的英雄 ID；若其中**任一**英雄的最后一次
「大改动」日期晚于比赛日期，则**整局作废**（严格口径）。

每个英雄的 `valid_from` = 其最后一次大改动的日期。两档口径：

| 档位 | 判定关键词 | 事件数 | 涉及英雄 |
| --- | --- | --- | --- |
| `tier_b`（保守，默认） | 重做 / 重塑 / 玩法升级 / 定位调整 | 90 | 69 |
| `tier_a`（宽泛） | tier_b + 机制 / 新增效果 / 移除效果 | 171 | 96 |

另有三个基于保守档 `tier_b` 的非破坏性变体：

| 变体 | 说明 |
| --- | --- |
| `hero_b` | 整局保留，过期英雄 ID 换成 `LEGACY = 0`；训练时跳过该动作样本，但保留动作占位以维持阶段正确 |
| `soft_b` | 整局保留，新增 `sample_weight = 1 - 0.5 × n_stale / 17` 列，训练时按权重计算 BC 损失 |
| `hero_soft_b` | 两者叠加 |

生成命令：`python scripts/build_rework_variants.py`。

明确排除「品质升级」「修复升级按钮异常」等非机制改动。日期按 Asia/Shanghai
从 `modify_time` 转换。

## 产出

位于 `data/processed/hero_reworks/`：

- `major_events_tier_{a,b}.csv` — 被判定为大改动的所有记录（含命中的关键词与证据文本）
- `hero_valid_from_tier_{a,b}.csv` — 每个英雄的最后大改动日期
- `games_valid_tier_{a,b}.parquet` — **过滤后的训练数据**，列结构与 `games.parquet` 完全一致
- `dropped_games_tier_{a,b}.csv` — 被作废比赛的审计表（含 `stale_hero_ids` / `n_stale`）
- `games_{hero_b,soft_b,hero_soft_b}.parquet` — 英雄级 / 软降权 / 叠加变体
- `impact_report.txt`、`variants_manifest.txt` — 各档位损失统计与变体摘要

| 档位 | 保留比赛 | 作废比赛 | 保留率 |
| --- | --- | --- | --- |
| `tier_b` | 2,450 | 7,407 | 24.9% |
| `tier_a` | 500 | 9,357 | 5.1% |

注意 `series.parquet` 未改动；如使用后需要按 `match_id` 重新对齐系列赛特征。

## 使用

```python
from kplbp.data.hero_reworks import filter_games, load_valid_from
import pandas as pd

games = pd.read_parquet("data/processed/games.parquet")
valid, dropped = filter_games(games, tier="tier_b")
```

很多脚本支持 `--games` 参数，可直接指向 `games_valid_tier_b.parquet`；
例如 `python scripts/train_outcome.py --data data/processed/hero_reworks/games_valid_tier_b.parquet`。
对于硬编码路径的脚本，请先备份原文件再替换。

重新生成：`python scripts/analyze_hero_reworks.py`（约 1 分钟）。

## 全局版本切点（黄金数据集）

除英雄级改动外，还加入一层**全局版本家族切换** cutoff：`GLOBAL_VERSION_CUTOFF =
2025-09-25`，来自天元之弈调整记录的 `version` 字段（V10x → V11x）。早于该日期的比赛
整体作废，因为装备/地图/赛季等全局机制已经换代。

- 生成：`python scripts/build_global_variants.py`
- 产出：`games_{global,global_strict_b,global_hero_b,global_soft_b,global_hero_soft_b}.parquet`
- 5-ban 局数：1,872（仅全局切点）→ 1,856（再叠加严格作废）；其中 2026 前训练局 396 → 387

注意：全局切点之后只剩 16 个过期英雄槽位，英雄级屏蔽/软降权与全局切点**几乎冗余**；
保留这些变体只是为了完整性。

## BC Agent 对照实验

```powershell
powershell -File scripts/run_rework_experiments.ps1
python scripts/summarize_rework_experiments.py
```

训练五个方案：基线、严格作废、英雄级屏蔽、软降权、英雄级+软降权；统一使用
2026 时间留出集与同一英雄空间（124 个英雄）。宽泛档因训练样本不足跳过；
严格档内部再叠加屏蔽/降权是空操作（已无过期英雄），不重复训练。

训练脚本为此支持两个新开关：
- `--weighted`：使用数据集的 `sample_weight` 列计算加权交叉熵
- `LEGACY = 0`：占位动作被 `DraftState.skip()` 消费，不产生训练样本

结果汇总在 `reports/bc_rework/summary.md`。

## 局限

- 关键词规则是启发式的；`tier_a` 可能把纯数值「机制调整」误判为大改动。
- `modify_time` 是公告/改动时间，不保证等于 KPL 赛场实际启用版本；如需更严格可再加 1–7 天缓冲。
- 严格整局作废会删除大量历史样本（见上表），建议在报告中同时给出过滤前后的对照实验。
