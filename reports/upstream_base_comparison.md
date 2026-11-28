# 干预前移对比：上游 base 的 GroupBalance vs ERM

> 预注册：docs/upstream_base_intervention_prereg.md；ERM-base=upstream_base_erm.json，GB-base=upstream_base_gb.json。
> 主对比 GB-base − ERM-base；selector 头部固定 ERM。教练动作一致率，不是胜率。

| 指标 | Δ [95% CI] |
|---|---|
| worst-group Top-3 | -0.13pp [-0.37, +0.11] (2/5) |
| overall Top-3 | -0.54pp [-0.72, -0.38] (0/5) |
| listwise NLL | +1.07pp [+0.86, +1.32] (5/5) |
| Brier | +0.20pp [+0.10, +0.29] (5/5) |

判定：**no_evidence**（预注册规则：≥4/5 正折且 CI 下界 >0）。
