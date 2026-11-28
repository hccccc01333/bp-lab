# 改变评估目标：优化胜率 vs 模仿教练

> 2026-11-19。研究提议：不模仿教练，直接优化胜率/阵容质量。
> 结论：**优化目标失败，且有清晰的机制解释——优化器诅咒（winner's curse）。**
> 这是第一个不是"selector 已吸收信号"的负面结果，而是"信号本身在优化下反转"。

## 一、为什么优化≠模仿（理论）

模仿目标：P(教练选 h | 状态)。selector 打分，top1/top3 准确率 ~0.28/0.55。
优化目标：argmax_h P(胜 | 阵容+h)。

若阵容胜率是**可加**的（P(win)=sigmoid(a+b·Σgain)），那每个 pick 的最优
就是 gain 最高的候选——贪心即全局最优，优化退化为"选最高 gain"。

## 二、阵容胜率确实是可加的（交互项全无效）

test 2026-10 AUC（Σgain baseline A=0.8008）：

| 模型 | AUC | 交互项系数 |
|---|---|---|
| A: Σgain only | 0.8008 | — |
| B: +role coverage | 0.8011 | 0.208 |
| C: +duo synergy | 0.8008 | 0.0 |
| D: +matchup residual | 0.8008 | -0.008 |
| E: all | 0.8011 | — |

**没有任何交互**。所以"优化阵容胜率"在模型层面 = 选最高 gain 英雄。

## 三、关键反转：选最高 gain 反而更输

在 1405 个 pick 决策上，比较"教练实际 pick" vs "候选池里 gain 最高的 pick"：

```
selector top1 == max-gain 的比例: 3.8%   (selector 根本不选最高 gain)
selector 与 max-gain 的平均 gain 差距: 0.191  (很大)
```

按 game 聚合，用各策略的阵容 gain 差预测真实胜负：

| 特征 | AUC | 系数 |
|---|---|---|
| **教练实际阵容的 gain 差** | **0.7743** | +2.82 |
| selector-opt 阵容的 gain 差 | 0.6004 | — |
| 每步取 max-gain 的阵容 gain 差 | **0.4902** | -0.04 (≈0) |
| best-available gain 差 | 0.4902 | — |

**教练选的英雄的日胜率能预测胜负（0.77），但"每步选当日最高胜率英雄"完全
不能（0.49，随机）**。加 best_diff 到 actual_V 上 AUC 不变（0.7746）。

## 四、机制：优化器诅咒（winner's curse）

为什么最高 gain 候选不灵：

```
max-gain 候选的平均 pick_rate: 0.131  (低)
教练实际 pick 的平均 pick_rate: 0.226  (高)
max-gain 候选里 win_rate==1.0 的比例: 48.5%  ← 几乎一半是小样本假象
```

赛事分段每天局数很少，win_rate=1.0 常来自 1-2 局。对 ~20 个候选取 argmax，
系统性地挑中这些**噪声虚高**的英雄——这是典型的优化器诅咒。单日收缩 k=0.05
不足以修复：加大 k 后 AUC 仍 0.49→0.52（始终随机）：

```
K=0.05: 0.488 | K=0.15: 0.492 | K=0.3: 0.510 | K=0.6: 0.517
```

## 五、结论

改变评估目标到"优化胜率"不仅没赢过模仿，反而暴露了一个更深的真相：

1. 阵容胜率是可加的 → 优化 = 选最高 gain；
2. 但 91m 赛事日胜率有严重的低样本噪声 → argmax 系统性挑中虚高值；
3. 所以**优化后的阵容反而随机（AUC 0.49），教练的实际选择反而强（0.77）**——
   教练通过"选高热度/高出场英雄"隐含地规避了小样本陷阱。
4. 这不是"selector 吸收了信号"，而是"直接优化该信号会被噪声欺骗"。

**实战含义**：不能用 91m 赛事日胜率直接做 pick 优化辅助。之前做的
bp_decision_aid 首-pick 辅助之所以只覆盖首 pick、增益有限，根源就在这里。

## 产物
```
scripts/lineup_quality_interactions.py -> reports/lineup_quality_interactions.json
scripts/optimization_regret.py         -> reports/optimization_regret.json
scripts/win_optimized_policy.py        -> reports/win_optimized_policy.json
scripts/optimizer_curse.py             -> reports/optimizer_curse.json
```
