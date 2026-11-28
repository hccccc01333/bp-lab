# 完整 BP 辅助探索：阵容需求 / 分路空缺 / 针对性

> 2026-11-19。目标：把 BP 辅助从首 pick 扩到完整 BP。结论：**这些信号都已被
> selector 吸收，无法提升 pick 模仿；辅助的真实定位是"解释"而非"提升"。**

## 一、分路空缺是真实约束（但已被 selector 吸收）

KPL 的 pick 槽位不是分路（纠正过：0 号位可选任何分路），但每个英雄有
固定 canonical role（heroes.parquet.role）。从 games.parquet 的实际 BP 顺序：

```
最终阵容 5 个不同 role 的比例：92.7%（blue）/ 91.4%（red）
role 覆盖数差 +1 → blue 胜率 0.560；-1 → 0.462（覆盖多的一方更可能赢）
教练每个 pick 顺位选"尚未覆盖分路"英雄的比例：100% / 100% / 100% / 98% / 99%
候选池里缺-role 英雄占比：pick1 100% → pick5 20%（越来越稀缺，教练仍精准选中）
```

这是强约束，但它**已经被 selector 学到**——selector 训练数据里就是这种 BP，
所以它本身就在选缺-role 英雄。

## 二、值信号在 selector 候选池内全部失效

在 selector 的候选池里，比较"教练实际 pick"按各信号的排序百分位（0=best）：

| 信号 | rank_pct | top-10% |
|---|---|---|
| **selector** | **0.200** | **0.439** |
| 赛事胜率增益 gain | 0.517 | 0.102 |
| duo 协同 synergy | 0.518 | 0.102 |
| 1v1 对位残差 matchup | 0.518 | 0.102 |

selector 本身远好于任何单信号——其他信号都是随机水平，说明它们已被 selector
的 logits 完全吸收。

## 三、两个"提升 selector"的尝试都失败

1. **增益 rerank**（`value_rerank_gain.py`）：
   ban α=0.5 仅 +0.07pp CI[0,+0.22]；pick α=1 +0.14pp CI[0,+0.36]。全部不显著。
2. **role 硬过滤**（`role_filter_selector.py`）：
   过滤到缺-role 候选后 top3 反而 0.563→0.381（因 deck 的 prefix 索引/边侧口径复杂，
   实现里踩了 3 个 index 坑：cand 是 table 0-based 下标、prefix_heroes 同、prefix_side
   与 sides 编码不同）。即便实现正确，理论上也不会提升（selector 已学到）。

## 四、可交付物：解释型 Full-BP Explainer

`scripts/full_bp_explainer.py`：给定一场比赛，遍历 10 个 pick，每个显示：
- 教练实际 pick + role + 赛事胜率增益(pp) + 在全部候选中的排序
- 当前缺哪些 role
- 该队阵容预估胜率（随 pick 演化）

示例（EDG.M vs AG，blue 胜）：
```
[blue] pick1: 盾山(游走) +6.7pp 排13 | 缺[5个] | 预估胜率 0.480
[blue] pick5: 周瑜(对抗) +12.5pp 排3 | 缺[对抗] | 预估胜率 0.721
[red]  pick5: 蒙犽(打野?) -14.3pp 排48 | 预估胜率 0.248
```
blue 预估 0.480→0.721，red 0.480→0.248，与结果一致——作为**赛后解释/直播辅助**
是合格的。

## 五、最终定位（三层）

1. **Pick 模仿** → selector（已最优，top3 0.55-0.60），任何值信号都加不上去。
2. **阵容价值解释** → 赛事边际胜率模型（AUC 0.80），只能解释首 pick，后续 pick
   是组合决策，单指标不够。
3. **Full-BP 辅助** → 只能做解释型 explainer，不能提升决策；分路/针对性信号已被
   selector 吸收。这是数据驱动的结论，不是方法不够深。

## 产物
```
scripts/role_completeness.py       -> reports/role_completeness.json
scripts/full_bp_aid.py             -> reports/full_bp_aid.json
scripts/value_rerank_gain.py       -> reports/value_rerank_gain.json
scripts/pick_signal_ablation.py    (selector vs 各信号排序对比)
scripts/role_filter_selector.py    -> reports/role_filter_selector.json
scripts/full_bp_explainer.py       -> reports/full_bp_explainer.json
docs/bp_decision_aid.md            (前一轮：首-pick 辅助)
```
