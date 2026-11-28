# 替代鲁棒单元对比（GroupBalance − ERM，R 协议）

> 预注册：docs/group_units_prereg.md；同一冻结缓存、同一模型、同一预算，只换 GroupBalance 的组标签。

| 组定义 | worst-group Top-3 Δ | overall Top-3 Δ | 判定 |
|---|---:|---:|---|
| tournament | -0.08pp [-0.32, +0.06] (3/5) | -0.05pp [-0.11, +0.02] (1/5) | no_evidence |
| patch | -0.23pp [-0.44, -0.04] (0/5) | -0.38pp [-0.51, -0.26] (0/5) | no_evidence |
| tournament_patch | -0.08pp [-0.35, +0.19] (2/5) | -0.44pp [-0.56, -0.34] (0/5) | no_evidence |
| bo | -0.60pp [-0.88, -0.32] (0/5) | -0.64pp [-0.85, -0.44] (0/5) | no_evidence |
| tournament_bo | -0.24pp [-0.46, +0.04] (1/5) | -0.34pp [-0.42, -0.26] (0/5) | no_evidence |

所有组定义均无正向证据；「赛事级再平衡无效」不是分组口径 artifact。
