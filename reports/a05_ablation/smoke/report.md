# P1 A05 特征 / 顺序消融

> 状态：`smoke_non_confirmatory`；同一 V4 `NOV_BLIND` cohort；claim_allowed=`False`。

## 预注册设计

- 矩阵：feature 3×order 2×schedule 4（fixed 4/8/12 + early-stop），本次 materialised cells=4。
- seeds=[42]，max_train_tasks=2000，batch_size=32，fixed checkpoints 共享 epoch_callback 轨迹。
- early-stop：max_epochs=12，patience=2，min_delta=0.0001，监控 validation NLL 并恢复最佳权重。
- cohort：n=880，series=8，sha256=`0a1f459413f2c844df1fb6f8c829b435b696737e528c1af63e73499068e3ec5d`。

## 主终点

- micro Top-3，`full - context_only`，fixed order，fixed_4：Δ=-0.0080，95% CI=[-0.0198, +0.0000]，raw p=0.1188，Holm p=0.3564。
- 层级 bootstrap：outer seed / inner series，B=100，seeds=1，series=8。
- 结论：no confirmatory claim (smoke/override or no Holm-significant favorable effect)。

## 各 cell 指标（跨 seed 均值 ± 样本 SD）

| cell | aggregation | Top-1 | Top-3 | NLL↓ | ECE↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| context_only__fixed__early_stop | micro | 0.0455 ± 0.0000 | 0.1034 ± 0.0000 | 4.7035 ± 0.0000 | 0.0123 ± 0.0000 |
| context_only__fixed__early_stop | series_macro | 0.0458 ± 0.0000 | 0.1047 ± 0.0000 | 4.7042 ± 0.0000 | 0.0127 ± 0.0000 |
| context_only__fixed__fixed_4 | micro | 0.0659 ± 0.0000 | 0.0955 ± 0.0000 | 4.7849 ± 0.0000 | 0.0527 ± 0.0000 |
| context_only__fixed__fixed_4 | series_macro | 0.0646 ± 0.0000 | 0.0943 ± 0.0000 | 4.7895 ± 0.0000 | 0.0543 ± 0.0000 |
| full__fixed__early_stop | micro | 0.0557 ± 0.0000 | 0.0886 ± 0.0000 | 4.8055 ± 0.0000 | 0.0385 ± 0.0000 |
| full__fixed__early_stop | series_macro | 0.0563 ± 0.0000 | 0.0875 ± 0.0000 | 4.8106 ± 0.0000 | 0.0372 ± 0.0000 |
| full__fixed__fixed_4 | micro | 0.0568 ± 0.0000 | 0.0875 ± 0.0000 | 4.9554 ± 0.0000 | 0.0742 ± 0.0000 |
| full__fixed__fixed_4 | series_macro | 0.0563 ± 0.0000 | 0.0859 ± 0.0000 | 4.9612 ± 0.0000 | 0.0737 ± 0.0000 |

## Micro 主分析（schedule × aggregation 家族内 Holm）

| schedule | contrast | metric | Δ | 95% CI | raw p | Holm p |
| --- | --- | --- | ---: | --- | ---: | ---: |
| fixed_4 | full_minus_context_only_fixed_order | top1 | -0.0091 | [-0.0209, +0.0048] | 0.297 | 0.3564 |
| fixed_4 | full_minus_context_only_fixed_order | top3 | -0.0080 | [-0.0198, +0.0000] | 0.1188 | 0.3564 |
| fixed_4 | full_minus_context_only_fixed_order | nll | +0.1705 | [+0.1251, +0.2266] | 0.0198 | 0.07921 |
| fixed_4 | full_minus_context_only_fixed_order | ece | +0.0215 | [-0.0071, +0.0383] | 0.1584 | 0.3564 |
| early_stop | full_minus_context_only_fixed_order | top1 | +0.0102 | [+0.0049, +0.0159] | 0.0198 | 0.07921 |
| early_stop | full_minus_context_only_fixed_order | top3 | -0.0148 | [-0.0369, +0.0045] | 0.2178 | 0.2178 |
| early_stop | full_minus_context_only_fixed_order | nll | +0.1020 | [+0.0540, +0.1596] | 0.0198 | 0.07921 |
| early_stop | full_minus_context_only_fixed_order | ece | +0.0262 | [+0.0041, +0.0293] | 0.0396 | 0.07921 |

## Series-macro 敏感性（schedule × aggregation 家族内 Holm）

| schedule | contrast | metric | Δ | 95% CI | raw p | Holm p |
| --- | --- | --- | ---: | --- | ---: | ---: |
| fixed_4 | full_minus_context_only_fixed_order | top1 | -0.0083 | [-0.0201, +0.0042] | 0.2376 | 0.2772 |
| fixed_4 | full_minus_context_only_fixed_order | top3 | -0.0083 | [-0.0190, -0.0008] | 0.05941 | 0.1782 |
| fixed_4 | full_minus_context_only_fixed_order | nll | +0.1717 | [+0.1252, +0.2309] | 0.0198 | 0.07921 |
| fixed_4 | full_minus_context_only_fixed_order | ece | +0.0194 | [-0.0035, +0.0364] | 0.1386 | 0.2772 |
| early_stop | full_minus_context_only_fixed_order | top1 | +0.0104 | [+0.0052, +0.0156] | 0.0198 | 0.07921 |
| early_stop | full_minus_context_only_fixed_order | top3 | -0.0172 | [-0.0417, +0.0037] | 0.1782 | 0.1782 |
| early_stop | full_minus_context_only_fixed_order | nll | +0.1064 | [+0.0572, +0.1648] | 0.0198 | 0.07921 |
| early_stop | full_minus_context_only_fixed_order | ece | +0.0246 | [+0.0135, +0.0366] | 0.0198 | 0.07921 |

## 解释边界

- 对比方向恒为 treatment − control；Top-1/Top-3 越高越好，NLL/ECE 越低越好。
- ECE 为 10 个等宽 bin 的 top-class ECE；micro 在重抽样内重算，series-macro 先逐 series 重算再等权平均。
- bootstrap 每次先抽 model seed，再在每个抽中的 seed 内独立抽整 series；同家族各 arm/metric 共用 draws。
- smoke / override 只验证运行层与产物，不构成确认性证据。
- 指标衡量教练动作一致性与概率质量，不是胜率或线上因果增益。
