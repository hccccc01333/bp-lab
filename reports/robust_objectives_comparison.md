# 鲁棒目标与超参敏感性（R 协议，vs ERM）

> 预注册：docs/robust_objectives_sensitivity_prereg.md。
> 基线报告 `group_dro_results_R.json` 为 seed42 首轮；新点均 seed42、steps=2500。

| 配置 | worst-group Top-3 Δ [95% CI] |
|---|---:|
| GroupDRO eta=0.01 (new) | +0.81pp [+0.07, +1.55] (3/5) |
| GroupDRO eta=0.05 (baseline) | +1.51pp [+0.09, +3.33] (4/5) |
| GroupDRO eta=0.10 (new) | +0.24pp [-0.62, +0.85] (4/5) |
| CVaR alpha=0.05 (new) | -5.40pp [-6.76, -4.08] (0/5) |
| CVaR alpha=0.10 (baseline) | -6.70pp [-9.84, -4.21] (0/5) |
| CVaR alpha=0.20 (new) | -5.48pp [-5.99, -4.98] (0/5) |
| BalancedSampling (exploratory) | +1.66pp [+0.63, +2.70] (5/5) |

多重比较未做 Bonferroni 校正；任何正向点都需在 F 协议与新 seed 复核后才能改变结论。
