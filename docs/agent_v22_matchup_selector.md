# v22：91m matchup 特征进 selector（无增量）

> 91m 1v1 对位矩阵全量跑完后，把 `matchup_score / coverage` 加进 Selector v2。
> 结论：**Top-3 仍约 46.8%，没有超过无 matchup 的 selector；Top-1 不变。**
> matchup 数据本身有效，但当前作为 selector 特征没有增量。

---

## 1. 数据

91m `getExplorer` 全量：

- 4,366 个有向对位任务；
- 覆盖：对抗路 926、中路 868、发育路 506、打野 1,122、游走 811；
- 映射到 124 个模型英雄后：3,698 个 cell，2,824 个 `n>=100`，744 个 `n>=1000`。

示例：

```text
嫦娥 vs 沈梦溪（中路）
合并样本 6,911
嫦娥方胜率 44.54%
```

## 2. 特征

对每个候选英雄：

- 己方/对方同分路已选英雄；
- 从 `matchup_prior.npz` 取 `prior_shrunk[role, candidate, opponent]`；
- 对手同分路英雄的平均 matchup；
- 覆盖比例。

加到 selector 现有特征后面，重新训练 Aug→Oct。

## 3. 结果（2026-10，3,300 决策）

| 方案 | Top-1 | Top-3 |
|---|---:|---:|
| v12 + 关系 + 91m meta | 25.27% | 44.85% |
| selector（无 matchup）seed42 | 25.12% | 46.30% |
| selector（无 matchup）seed43 | 25.42% | 46.82% |
| **selector + matchup** seed42 | 25.18% | **46.76%** |
| **selector + matchup** seed43 | 25.42% | **46.82%** |

配对 bootstrap（seed42）：

```text
Top-1 -0.09pp, CI [-0.64, +0.45]
Top-3 +1.91pp, CI [+0.94, +2.88]
```

相对无 matchup 的 selector，Top-3 没有提升；Top-1 也没有。

## 4. 门控

阈值在 Sep 上选到 1.1，Oct 上不触发覆盖，gated Top-3 = base 44.85%。  
结论和 v21 一样：绝对 margin 阈值不可迁移，门控无效。

## 5. 解释

- v12/v9 的候选排序已经包含了大量 meta/关系/lineup 信息；
- matchup 是**同分路 1v1 聚合**，而 selector 的候选排序还受 Ban、组合、选手池影响；
- Camp/候选的 role 分配是英雄主定位，lane swap 会稀释 matchup 特征；
- 91m matchup 更适合做**层级模型里的对位项**或解释，而不是直接塞进小 selector。

## 6. 结论

- 不把 matchup 作为 selector 默认特征；
- 91m 对位矩阵保留，用于：
  - 层级 matchup 模型；
  - Ban 的 denial value；
  - 解释/可视化；
- 当前 selector 仍以 **Aug 训练 + 无门控 + seed 42/43** 为最佳实验配置，Top-3 约 46.3–46.8%。

## 7. 产物

```text
data/processed/91m/matchup_matrix.npz
data/processed/91m/matchup_prior.npz
reports/91m_matchups.json
reports/selector_v2_matchup_full.json
reports/selector_v2_matchup_full_s43.json
```
