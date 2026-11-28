# 91m 数据源探查：是否存在低噪声的赛事胜率字段

> 2026-11-19。为修复优化器诅咒，查现有 91m 数据有无更长窗口/更高样本量字段。

## 一、数据字段清单（全部现有 91m 数据）

| 数据源 | 字段 | 窗口/样本量 |
|---|---|---|
| `hero_daily.parquet` (charts) | 每天×每英雄×5分段 的 win/pick/ban rate | **单日**，只有 pick_rate 作为样本量代理，无局数 |
| `hero_info.parquet` (info API) | winRate[4], pickRate[4] | 4 个值 = 全分段/1350+/顶端排位/巅峰千强（**不含赛事**），是当前快照，无窗口、无样本量 |
| `ranking_0_hero_stats` | allWinRate, early/mid/late | 全分段当前快照，无样本量；且是 11-10 快照，若用于历史对局会**时间泄漏** |
| `matchup_prior.npz` | `n` (5,124,124) | 1v1 对位**配对**样本量，非单英雄胜率样本量 |
| `meta_prior.npz` | prior (822,124) | 模型 prior（范围±2），非胜率 |
| app caches | 仅菜单/导航 | 无统计字段 |

**结论：不存在现成的"长窗口 赛事胜率 + 样本量"字段。** 唯一赛事胜率是逐日的，
且只有 pick_rate 作为样本量代理。

## 二、用现有数据构造长窗口（pick_rate 加权）

```
wr_smooth[day,h] = Σ_{d in window} wr[d,h]*pr[d,h] / Σ pr[d,h]
```

重测优化器诅咒（max-gain 阵容 diff 预测真实胜负，165 games）：

| 窗口 W | max-gain AUC | 教练实际 gain AUC |
|---|---|---|
| 1 (单日) | 0.458 | 0.519 |
| 3 | 0.469 | 0.499 |
| 7 | 0.520 | 0.507 |
| 14 | 0.539 | 0.535 |
| 30 | 0.517 | 0.541 |

**长窗口也修不好**：max-gain AUC 全程 0.46–0.54（随机），教练实际 gain 也只有
0.50–0.54。注意这里教练实际 gain 的 AUC（0.52）远低于之前用严格单日收缩的
0.77——因为长窗口抹掉了那个 1 天时效的强信号（lag1 0.81 → lag2 0.56）。

## 三、结论：数据层面的硬限制

1. 91m 赛事胜率**逐日且低样本**（pick_rate ~0.13，48.5% 的 max-gain 候选 wr=1.0）；
2. 单日信号强但 1 天衰减，argmax 被噪声主导 → 优化器诅咒；
3. 长窗口降噪但同时抹掉信号（赛事信号只有 1 天时效）→ 仍随机；
4. **没有任何现有字段能同时提供"赛事分段 + 高样本量 + 长窗口"**——
   info/ranking 的分段胜率是全分段类快照（非赛事），且是未来快照有时间泄漏。

所以"换一个噪声更小的胜率信号源"在当前数据里**不可行**。这条路径在数据层面关闭。

## 四、整体定位

优化目标方向（改评估目标→优化胜率）最终结论：
- 阵容胜率可加，优化=选 max-gain；
- 但赛事日胜率低样本 → argmax 中选噪声 → 优化阵容随机（0.49）；
- 教练实际选择反而强（0.77），因为它避开低样本陷阱；
- 长窗口/其他字段都无法提供低噪声的赛事胜率。

这是数据驱动的硬限制，不是方法不够深。

## 产物
```
scripts/lineup_quality_interactions.py -> reports/lineup_quality_interactions.json
scripts/optimization_regret.py         -> reports/optimization_regret.json
scripts/win_optimized_policy.py        -> reports/win_optimized_policy.json
scripts/optimizer_curse.py             -> reports/optimizer_curse.json
scripts/long_window_91m.py             -> reports/long_window_91m.json
docs/optimization_vs_imitation.md
```
