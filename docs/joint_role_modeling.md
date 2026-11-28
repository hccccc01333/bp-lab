# 联合分路决策探索：结论与关键 bug

> 2026-11-19。目标：把分路分配作为显式决策变量，看能否超越扁平 selector。
> 结论：**selector 已经完美隐式遵守分路约束，显式联合建模没有空间。**

## 一、过程中的关键 bug（差点得出错误结论）

第一版 `selector_role_compliance.py` 得出"selector top1 只有 61% 是缺位角色，
39% 违反约束"——看起来有巨大修正空间。**这是 bug**：

`prefix_heroes` 同时包含 ban 和 pick（`prefix_kind`: 0=ban, 1=pick）。
我只按 side 过滤，把禁用的英雄也算成"我方的 pick"，导致一边有 9 个英雄、
expert-in-missing 只有 50%。

修正（`prefix_side==side AND prefix_kind==1`）后：

```
expert-role-in-missing:  0.998  (与 game-level 100% 一致)
selector top1 缺位角色:  1.000  ←  selector 完美遵守
selector top3 含缺位角色: 1.000
```

role_filter 硬过滤 result：baseline 与 filtered 完全相同（0.276/0.555）——
因为 selector 本来就已经只在缺位角色里选。**没有任何修正空间。**

教训：v27 deck 的 prefix_heroes 是动作历史（ban+pick 混合），任何"我方已选
英雄"的提取都必须同时过滤 `prefix_kind==1`。之前多个脚本（binding_belief,
opponent_desire 等）也用 prefix_heroes，需确认它们是否正确过滤了 kind。

## 二、分路选择本身的可预测性

game-level（games.parquet 真实 BP 顺序，无 deck 问题）：

```
最终阵容覆盖 5 role: 92.7%
教练每次选缺位角色: ~100%
多缺位时，教练选"最强英雄所在 role"的比例: 0.366（接近随机）
→ 分路选择不是由英雄强度决定的，但它也几乎不可被其他简单特征预测
```

## 三、显式 role-level 模型失败

在 1105 个"多缺位且教练选了缺位角色"的决策上，预测教练选哪个 role：

| 策略 | 准确率 |
|---|---|
| baseline: selector top1 的 role | **0.5122** |
| role-agg sum of selector scores | 0.4326 |
| role-agg max | 0.5122 |
| role-agg mean | 0.4887 |
| role-agg + win-rate gain | 无提升 |

selector 对 role 的隐式选择无法被任何显式聚合超越。gain 依然没有增量。

## 四、最终结论

研究提议的"把分路分配作为决策变量联合建模"方向，在深入尝试后关闭：

1. selector 的 top1 **100% 是缺位角色**——分路约束已经被它隐式学到；
2. 显式 role-level 聚合（sum/max/mean + gain）都无法超越它的隐式选择；
3. 硬过滤 role 与 baseline 完全相同。

这三个结果一致地说明：selector 的扁平英雄排序已经同时解决了"选哪个 role"
和"该 role 下选哪个英雄"两个子问题。联合建模不会带来信息增益。

**这是数据驱动的关闭，和之前"体系不可计算"那次不同**：这次是实测了 selector
行为 + 显式模型对比，确认约束已被吸收。

## 五、分路优先级（补充测试）

用户追问"分路优先级"——测了角色之间是否有稳定先后偏好：

```
全局 role 频率几乎均匀 (~0.20 每个) — 没有全局优先级
但条件于缺位集合，有稳定倾向。从 train(08-09) 估计的优先级排序：
  08: sup > adc > mid > top > jg
  09: sup > adc > jg > mid > top     (前两名稳定，后三名有波动)
→ 游走/射手优先被 pick，打野最后（与"打野核心优先"的直觉相反）
```

train→test：
```
uniform baseline:       0.321
train-priority acc:     0.446  (有信号，但弱于 selector 的 0.512)
```

**融合到 selector（关键测试）**：把 log(role priority) 加到候选分数上：

| alpha | top1 | top3 |
|---|---|---|
| 0.0 | 0.2905 | 0.5665 |
| 0.4 | 0.2896 | 0.5529 |
| 1.5 | 0.2941 | 0.5231 |

top1 几乎不变，top3 单调下降。**分路优先级与 selector 不互补**——selector 已经
隐式学到了同样的优先级，显式加入只会稀释它。

## 结论（完整）

值信号、阵容价值、分路约束、联合建模、分路优先级——五条路径全部实测，
结论一致：selector 的扁平排序已经吸收了这些信号。分路优先级确实存在
(sup>adc>...>jg，稳定)，但它已被 selector 隐式编码，显式加入无增益。

## 产物
```
scripts/selector_role_compliance.py   -> reports/selector_role_compliance.json
scripts/role_choice_analysis.py       -> reports/role_choice_analysis.json
scripts/role_level_model.py           -> reports/role_level_model.json
scripts/role_priority.py              -> role 分布统计
scripts/role_priority_model.py        -> reports/role_priority_model.json
scripts/role_priority_fusion.py       -> reports/role_priority_fusion.json
docs/full_bp_aid.md                    (上一轮：值信号被 selector 吸收)
```
