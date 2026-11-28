# 缺口③重做结论：换掉鲁棒单元（2026-11-20）

> 预注册：[docs/group_units_prereg.md](../docs/group_units_prereg.md)
> 对比：[reports/group_units_comparison.md](group_units_comparison.md)

## 1. 做了什么

原实验里 group = tournament id，R 的最差组几乎总是样本最小的赛事，
因此「无增益」可能是分组口径 artifact。本轮在冻结缓存、同一模型、同一 250-step 预算、
双 seed、R 5 cutoff 上只替换 GroupBalance 的组标签，跑了 4 种替代定义：
版本补丁（patch）、赛事×补丁、赛制（BO）、赛事×赛制。

## 2. 结果（GroupBalance − ERM，worst-group Top-3）

| 组定义 | worst-group Top-3 Δ [95% CI] | overall Δ | 正折 |
|---|---:|---:|---:|
| tournament（控制） | −0.08pp [−0.32, +0.06] | −0.05pp | 3/5 |
| patch | −0.23pp [−0.44, −0.04] | −0.38pp | 0/5 |
| tournament×patch | −0.08pp [−0.35, +0.19] | −0.44pp | 2/5 |
| BO | **−0.60pp [−0.88, −0.32]** | −0.64pp | 0/5 |
| tournament×BO | −0.24pp [−0.46, +0.04] | −0.34pp | 1/5 |

五种口径全部 `no_evidence`。按赛制分组时退化最明显：BO5/BO7 权重重分配直接损害了
总体一致率，CI 上界仍为负。

## 3. 怎么读

- 换组不是「换个说法就能救活」：所有替代口径下 GroupBalance 都没有 worst-group 增益，
  多数口径的总体差还显著为负。
- 因此原结论的边界条件可以收紧：不是「只用 tournament 定义时失效」，而是
  **在本数据集、本代理指标、本干预位置上，赛事/版本/赛制三种漂移单元都不支持赛事再平衡**。
- BO 口径只有 2–3 个有效组，worst group 由大样本组决定，反而更接近 overall；
  它仍没有正向，说明不是「小赛事样本噪声」单一因素。

## 4. 决策

不改部署，关闭「重定义鲁棒单元」这条补救路径。仍是教练动作一致率，不是胜负；
F 协议与新 seed 未在本轮重跑，因此不声称跨协议稳健性（缺口⑥另行处理）。

## 5. 复现

```bash
for mode in patch tournament_patch bo tournament_bo; do
  .venv_llm\Scripts\python.exe -I scripts/experiment_selector_group_balance.py \
    --protocol R --group-mode $mode --seeds 42 43 --steps 250 \
    --report reports/group_units_${mode}.json
done
.venv_llm\Scripts\python.exe -I scripts/compare_group_units.py
```
