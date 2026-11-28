# P1 A05 特征 / 顺序消融

> 状态：`pre_registered`；同一 V4 `NOV_BLIND` cohort；claim_allowed=`True`。

## 预注册设计

- 矩阵：feature 3×order 2×schedule 4（fixed 4/8/12 + early-stop），本次 materialised cells=24。
- seeds=[42, 43, 44]，max_train_tasks=50000，batch_size=32，fixed checkpoints 共享 epoch_callback 轨迹。
- early-stop：max_epochs=12，patience=2，min_delta=0.0001，监控 validation NLL 并恢复最佳权重。
- cohort：n=880，series=8，sha256=`0a1f459413f2c844df1fb6f8c829b435b696737e528c1af63e73499068e3ec5d`。

## 主终点

- micro Top-3，`full - context_only`，fixed order，fixed_8：Δ=+0.0455，95% CI=[+0.0303, +0.0613]，raw p=0.001998，Holm p=0.03996。
- 层级 bootstrap：outer seed / inner series，B=1000，seeds=3，series=8。
- 结论：confirmatory evidence at Holm alpha 0.05。

## 各 cell 指标（跨 seed 均值 ± 样本 SD）

| cell | aggregation | Top-1 | Top-3 | NLL↓ | ECE↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| context_only__fixed__early_stop | micro | 0.1924 ± 0.0082 | 0.3860 ± 0.0099 | 3.1915 ± 0.0292 | 0.0724 ± 0.0074 |
| context_only__fixed__early_stop | series_macro | 0.1906 ± 0.0077 | 0.3861 ± 0.0110 | 3.1871 ± 0.0268 | 0.0725 ± 0.0080 |
| context_only__fixed__fixed_12 | micro | 0.1902 ± 0.0068 | 0.3864 ± 0.0093 | 3.1953 ± 0.0275 | 0.0750 ± 0.0046 |
| context_only__fixed__fixed_12 | series_macro | 0.1885 ± 0.0070 | 0.3870 ± 0.0095 | 3.1909 ± 0.0254 | 0.0754 ± 0.0048 |
| context_only__fixed__fixed_4 | micro | 0.1708 ± 0.0043 | 0.3818 ± 0.0120 | 3.2419 ± 0.0128 | 0.0768 ± 0.0101 |
| context_only__fixed__fixed_4 | series_macro | 0.1707 ± 0.0035 | 0.3823 ± 0.0108 | 3.2357 ± 0.0125 | 0.0766 ± 0.0091 |
| context_only__fixed__fixed_8 | micro | 0.1773 ± 0.0108 | 0.3837 ± 0.0125 | 3.1969 ± 0.0196 | 0.0725 ± 0.0049 |
| context_only__fixed__fixed_8 | series_macro | 0.1752 ± 0.0119 | 0.3835 ± 0.0126 | 3.1912 ± 0.0161 | 0.0719 ± 0.0052 |
| context_only__shuffle__early_stop | micro | 0.1549 ± 0.0058 | 0.3216 ± 0.0140 | 3.4329 ± 0.0282 | 0.0749 ± 0.0027 |
| context_only__shuffle__early_stop | series_macro | 0.1530 ± 0.0060 | 0.3198 ± 0.0127 | 3.4355 ± 0.0250 | 0.0758 ± 0.0031 |
| context_only__shuffle__fixed_12 | micro | 0.1553 ± 0.0063 | 0.3345 ± 0.0063 | 3.4560 ± 0.0117 | 0.0753 ± 0.0067 |
| context_only__shuffle__fixed_12 | series_macro | 0.1542 ± 0.0068 | 0.3326 ± 0.0052 | 3.4624 ± 0.0101 | 0.0752 ± 0.0059 |
| context_only__shuffle__fixed_4 | micro | 0.1580 ± 0.0099 | 0.3231 ± 0.0024 | 3.4670 ± 0.0365 | 0.0672 ± 0.0105 |
| context_only__shuffle__fixed_4 | series_macro | 0.1564 ± 0.0089 | 0.3219 ± 0.0038 | 3.4670 ± 0.0370 | 0.0667 ± 0.0091 |
| context_only__shuffle__fixed_8 | micro | 0.1580 ± 0.0099 | 0.3367 ± 0.0150 | 3.4509 ± 0.0170 | 0.0786 ± 0.0071 |
| context_only__shuffle__fixed_8 | series_macro | 0.1564 ± 0.0106 | 0.3345 ± 0.0142 | 3.4545 ± 0.0150 | 0.0788 ± 0.0071 |
| full__fixed__early_stop | micro | 0.2220 ± 0.0211 | 0.4341 ± 0.0052 | 3.1411 ± 0.0208 | 0.0902 ± 0.0076 |
| full__fixed__early_stop | series_macro | 0.2193 ± 0.0198 | 0.4332 ± 0.0031 | 3.1440 ± 0.0247 | 0.0925 ± 0.0103 |
| full__fixed__fixed_12 | micro | 0.2220 ± 0.0211 | 0.4341 ± 0.0052 | 3.1411 ± 0.0208 | 0.0902 ± 0.0076 |
| full__fixed__fixed_12 | series_macro | 0.2193 ± 0.0198 | 0.4332 ± 0.0031 | 3.1440 ± 0.0247 | 0.0925 ± 0.0103 |
| full__fixed__fixed_4 | micro | 0.2019 ± 0.0147 | 0.4000 ± 0.0104 | 3.2322 ± 0.0715 | 0.0905 ± 0.0086 |
| full__fixed__fixed_4 | series_macro | 0.2009 ± 0.0134 | 0.3986 ± 0.0107 | 3.2326 ± 0.0696 | 0.0924 ± 0.0072 |
| full__fixed__fixed_8 | micro | 0.2129 ± 0.0223 | 0.4292 ± 0.0024 | 3.1514 ± 0.0228 | 0.0910 ± 0.0059 |
| full__fixed__fixed_8 | series_macro | 0.2095 ± 0.0215 | 0.4278 ± 0.0049 | 3.1517 ± 0.0175 | 0.0929 ± 0.0053 |
| full__shuffle__early_stop | micro | 0.1898 ± 0.0080 | 0.3617 ± 0.0106 | 3.3445 ± 0.0170 | 0.0861 ± 0.0044 |
| full__shuffle__early_stop | series_macro | 0.1878 ± 0.0072 | 0.3601 ± 0.0066 | 3.3524 ± 0.0180 | 0.0871 ± 0.0030 |
| full__shuffle__fixed_12 | micro | 0.1951 ± 0.0154 | 0.3598 ± 0.0073 | 3.3362 ± 0.0182 | 0.0819 ± 0.0093 |
| full__shuffle__fixed_12 | series_macro | 0.1931 ± 0.0133 | 0.3585 ± 0.0039 | 3.3439 ± 0.0149 | 0.0831 ± 0.0075 |
| full__shuffle__fixed_4 | micro | 0.1693 ± 0.0060 | 0.3337 ± 0.0144 | 3.4435 ± 0.0098 | 0.0755 ± 0.0085 |
| full__shuffle__fixed_4 | series_macro | 0.1663 ± 0.0075 | 0.3311 ± 0.0165 | 3.4472 ± 0.0069 | 0.0774 ± 0.0085 |
| full__shuffle__fixed_8 | micro | 0.1848 ± 0.0098 | 0.3568 ± 0.0149 | 3.3572 ± 0.0176 | 0.0912 ± 0.0087 |
| full__shuffle__fixed_8 | series_macro | 0.1818 ± 0.0094 | 0.3542 ± 0.0120 | 3.3631 ± 0.0141 | 0.0926 ± 0.0087 |
| prefix_only__fixed__early_stop | micro | 0.1902 ± 0.0091 | 0.3644 ± 0.0210 | 3.4329 ± 0.0621 | 0.0794 ± 0.0083 |
| prefix_only__fixed__early_stop | series_macro | 0.1911 ± 0.0099 | 0.3656 ± 0.0198 | 3.4322 ± 0.0668 | 0.0799 ± 0.0093 |
| prefix_only__fixed__fixed_12 | micro | 0.1913 ± 0.0095 | 0.3670 ± 0.0179 | 3.4330 ± 0.0623 | 0.0791 ± 0.0081 |
| prefix_only__fixed__fixed_12 | series_macro | 0.1922 ± 0.0099 | 0.3681 ± 0.0167 | 3.4323 ± 0.0669 | 0.0800 ± 0.0093 |
| prefix_only__fixed__fixed_4 | micro | 0.1659 ± 0.0068 | 0.3345 ± 0.0017 | 3.4189 ± 0.0434 | 0.0742 ± 0.0120 |
| prefix_only__fixed__fixed_4 | series_macro | 0.1665 ± 0.0057 | 0.3337 ± 0.0021 | 3.4184 ± 0.0469 | 0.0751 ± 0.0127 |
| prefix_only__fixed__fixed_8 | micro | 0.1856 ± 0.0037 | 0.3583 ± 0.0216 | 3.4194 ± 0.0633 | 0.0756 ± 0.0047 |
| prefix_only__fixed__fixed_8 | series_macro | 0.1858 ± 0.0048 | 0.3569 ± 0.0211 | 3.4185 ± 0.0665 | 0.0750 ± 0.0049 |
| prefix_only__shuffle__early_stop | micro | 0.1515 ± 0.0091 | 0.2962 ± 0.0145 | 3.6270 ± 0.0207 | 0.0797 ± 0.0146 |
| prefix_only__shuffle__early_stop | series_macro | 0.1512 ± 0.0091 | 0.2960 ± 0.0144 | 3.6279 ± 0.0181 | 0.0784 ± 0.0144 |
| prefix_only__shuffle__fixed_12 | micro | 0.1542 ± 0.0105 | 0.2932 ± 0.0108 | 3.6213 ± 0.0127 | 0.0813 ± 0.0173 |
| prefix_only__shuffle__fixed_12 | series_macro | 0.1543 ± 0.0102 | 0.2911 ± 0.0107 | 3.6230 ± 0.0102 | 0.0791 ± 0.0161 |
| prefix_only__shuffle__fixed_4 | micro | 0.1371 ± 0.0013 | 0.2720 ± 0.0204 | 3.6680 ± 0.0312 | 0.0781 ± 0.0023 |
| prefix_only__shuffle__fixed_4 | series_macro | 0.1354 ± 0.0010 | 0.2700 ± 0.0211 | 3.6683 ± 0.0324 | 0.0786 ± 0.0033 |
| prefix_only__shuffle__fixed_8 | micro | 0.1390 ± 0.0067 | 0.2920 ± 0.0093 | 3.6356 ± 0.0177 | 0.0840 ± 0.0039 |
| prefix_only__shuffle__fixed_8 | series_macro | 0.1377 ± 0.0053 | 0.2910 ± 0.0093 | 3.6349 ± 0.0229 | 0.0837 ± 0.0045 |

## Micro 主分析（schedule × aggregation 家族内 Holm）

| schedule | contrast | metric | Δ | 95% CI | raw p | Holm p |
| --- | --- | --- | ---: | --- | ---: | ---: |
| fixed_4 | full_minus_context_only_fixed_order | top1 | +0.0311 | [+0.0124, +0.0533] | 0.001998 | 0.05594 |
| fixed_4 | full_minus_context_only_fixed_order | top3 | +0.0182 | [+0.0054, +0.0306] | 0.01798 | 0.2517 |
| fixed_4 | full_minus_context_only_fixed_order | nll | -0.0097 | [-0.0703, +0.0545] | 0.8052 | 1 |
| fixed_4 | full_minus_context_only_fixed_order | ece | +0.0137 | [-0.0285, +0.0131] | 0.6893 | 1 |
| fixed_4 | full_minus_prefix_only_fixed_order | top1 | +0.0360 | [+0.0147, +0.0551] | 0.001998 | 0.05594 |
| fixed_4 | full_minus_prefix_only_fixed_order | top3 | +0.0655 | [+0.0497, +0.0806] | 0.001998 | 0.05594 |
| fixed_4 | full_minus_prefix_only_fixed_order | nll | -0.1866 | [-0.2790, -0.0647] | 0.001998 | 0.05594 |
| fixed_4 | full_minus_prefix_only_fixed_order | ece | +0.0163 | [-0.0178, +0.0263] | 0.7353 | 1 |
| fixed_4 | shuffle_minus_fixed_full_features | top1 | -0.0326 | [-0.0547, -0.0131] | 0.003996 | 0.06394 |
| fixed_4 | shuffle_minus_fixed_full_features | top3 | -0.0663 | [-0.0909, -0.0431] | 0.001998 | 0.05594 |
| fixed_4 | shuffle_minus_fixed_full_features | nll | +0.2113 | [+0.1299, +0.2787] | 0.001998 | 0.05594 |
| fixed_4 | shuffle_minus_fixed_full_features | ece | -0.0150 | [-0.0108, +0.0196] | 0.4875 | 1 |
| fixed_4 | full_minus_context_only_shuffle_order | top1 | +0.0114 | [-0.0012, +0.0236] | 0.08192 | 0.983 |
| fixed_4 | full_minus_context_only_shuffle_order | top3 | +0.0106 | [-0.0112, +0.0275] | 0.2837 | 1 |
| fixed_4 | full_minus_context_only_shuffle_order | nll | -0.0235 | [-0.0542, +0.0090] | 0.2158 | 1 |
| fixed_4 | full_minus_context_only_shuffle_order | ece | +0.0083 | [-0.0071, +0.0277] | 0.2657 | 1 |
| fixed_4 | full_minus_prefix_only_shuffle_order | top1 | +0.0322 | [+0.0203, +0.0440] | 0.001998 | 0.05594 |
| fixed_4 | full_minus_prefix_only_shuffle_order | top3 | +0.0617 | [+0.0424, +0.0827] | 0.001998 | 0.05594 |
| fixed_4 | full_minus_prefix_only_shuffle_order | nll | -0.2244 | [-0.2524, -0.1930] | 0.001998 | 0.05594 |
| fixed_4 | full_minus_prefix_only_shuffle_order | ece | -0.0026 | [-0.0159, +0.0152] | 0.9031 | 1 |
| fixed_4 | fixed_4_minus_fixed_8_full_fixed_order | top1 | -0.0110 | [-0.0304, +0.0033] | 0.1678 | 1 |
| fixed_4 | fixed_4_minus_fixed_8_full_fixed_order | top3 | -0.0292 | [-0.0440, -0.0155] | 0.001998 | 0.05594 |
| fixed_4 | fixed_4_minus_fixed_8_full_fixed_order | nll | +0.0808 | [+0.0344, +0.1395] | 0.001998 | 0.05594 |
| fixed_4 | fixed_4_minus_fixed_8_full_fixed_order | ece | -0.0005 | [-0.0231, +0.0083] | 0.3716 | 1 |
| fixed_4 | fixed_4_minus_fixed_8_full_shuffle_order | top1 | -0.0155 | [-0.0320, -0.0044] | 0.003996 | 0.06394 |
| fixed_4 | fixed_4_minus_fixed_8_full_shuffle_order | top3 | -0.0231 | [-0.0515, +0.0005] | 0.06593 | 0.8571 |
| fixed_4 | fixed_4_minus_fixed_8_full_shuffle_order | nll | +0.0863 | [+0.0504, +0.1251] | 0.001998 | 0.05594 |
| fixed_4 | fixed_4_minus_fixed_8_full_shuffle_order | ece | -0.0157 | [-0.0190, +0.0023] | 0.1499 | 1 |
| fixed_8 | full_minus_context_only_fixed_order | top1 | +0.0356 | [+0.0193, +0.0510] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_context_only_fixed_order | top3 | +0.0455 | [+0.0303, +0.0613] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_context_only_fixed_order | nll | -0.0455 | [-0.1025, +0.0049] | 0.09191 | 0.4595 |
| fixed_8 | full_minus_context_only_fixed_order | ece | +0.0185 | [-0.0145, +0.0221] | 0.5614 | 1 |
| fixed_8 | full_minus_prefix_only_fixed_order | top1 | +0.0273 | [+0.0027, +0.0517] | 0.02597 | 0.1818 |
| fixed_8 | full_minus_prefix_only_fixed_order | top3 | +0.0708 | [+0.0504, +0.0914] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_prefix_only_fixed_order | nll | -0.2680 | [-0.3527, -0.1868] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_prefix_only_fixed_order | ece | +0.0155 | [-0.0127, +0.0387] | 0.3936 | 1 |
| fixed_8 | shuffle_minus_fixed_full_features | top1 | -0.0280 | [-0.0464, -0.0062] | 0.007992 | 0.07193 |
| fixed_8 | shuffle_minus_fixed_full_features | top3 | -0.0723 | [-0.0928, -0.0517] | 0.001998 | 0.03996 |
| fixed_8 | shuffle_minus_fixed_full_features | nll | +0.2058 | [+0.1612, +0.2524] | 0.001998 | 0.03996 |
| fixed_8 | shuffle_minus_fixed_full_features | ece | +0.0002 | [-0.0136, +0.0225] | 0.5235 | 1 |
| fixed_8 | full_minus_context_only_shuffle_order | top1 | +0.0269 | [+0.0125, +0.0423] | 0.003996 | 0.03996 |
| fixed_8 | full_minus_context_only_shuffle_order | top3 | +0.0201 | [+0.0047, +0.0333] | 0.00999 | 0.07992 |
| fixed_8 | full_minus_context_only_shuffle_order | nll | -0.0937 | [-0.1336, -0.0487] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_context_only_shuffle_order | ece | +0.0126 | [+0.0010, +0.0269] | 0.03197 | 0.1918 |
| fixed_8 | full_minus_prefix_only_shuffle_order | top1 | +0.0458 | [+0.0280, +0.0629] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_prefix_only_shuffle_order | top3 | +0.0648 | [+0.0457, +0.0847] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_prefix_only_shuffle_order | nll | -0.2783 | [-0.3144, -0.2399] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_prefix_only_shuffle_order | ece | +0.0072 | [-0.0131, +0.0189] | 0.7852 | 1 |
| fixed_12 | full_minus_context_only_fixed_order | top1 | +0.0318 | [+0.0042, +0.0601] | 0.01998 | 0.2997 |
| fixed_12 | full_minus_context_only_fixed_order | top3 | +0.0477 | [+0.0309, +0.0664] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_context_only_fixed_order | nll | -0.0542 | [-0.1124, +0.0029] | 0.06793 | 0.8831 |
| fixed_12 | full_minus_context_only_fixed_order | ece | +0.0152 | [-0.0173, +0.0427] | 0.4595 | 1 |
| fixed_12 | full_minus_prefix_only_fixed_order | top1 | +0.0307 | [+0.0086, +0.0536] | 0.00999 | 0.1598 |
| fixed_12 | full_minus_prefix_only_fixed_order | top3 | +0.0670 | [+0.0414, +0.0910] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_prefix_only_fixed_order | nll | -0.2920 | [-0.3688, -0.2292] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_prefix_only_fixed_order | ece | +0.0111 | [-0.0170, +0.0324] | 0.5854 | 1 |
| fixed_12 | shuffle_minus_fixed_full_features | top1 | -0.0269 | [-0.0444, -0.0088] | 0.007992 | 0.1359 |
| fixed_12 | shuffle_minus_fixed_full_features | top3 | -0.0742 | [-0.0880, -0.0607] | 0.001998 | 0.05594 |
| fixed_12 | shuffle_minus_fixed_full_features | nll | +0.1951 | [+0.1419, +0.2409] | 0.001998 | 0.05594 |
| fixed_12 | shuffle_minus_fixed_full_features | ece | -0.0083 | [-0.0191, +0.0184] | 0.951 | 1 |
| fixed_12 | full_minus_context_only_shuffle_order | top1 | +0.0398 | [+0.0238, +0.0571] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_context_only_shuffle_order | top3 | +0.0254 | [+0.0126, +0.0399] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_context_only_shuffle_order | nll | -0.1198 | [-0.1636, -0.0733] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_context_only_shuffle_order | ece | +0.0067 | [-0.0073, +0.0227] | 0.2977 | 1 |
| fixed_12 | full_minus_prefix_only_shuffle_order | top1 | +0.0409 | [+0.0274, +0.0548] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_prefix_only_shuffle_order | top3 | +0.0667 | [+0.0491, +0.0853] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_prefix_only_shuffle_order | nll | -0.2851 | [-0.3194, -0.2530] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_prefix_only_shuffle_order | ece | +0.0007 | [-0.0155, +0.0170] | 0.7113 | 1 |
| fixed_12 | fixed_12_minus_fixed_8_full_fixed_order | top1 | +0.0091 | [-0.0041, +0.0196] | 0.1618 | 1 |
| fixed_12 | fixed_12_minus_fixed_8_full_fixed_order | top3 | +0.0049 | [-0.0058, +0.0152] | 0.3596 | 1 |
| fixed_12 | fixed_12_minus_fixed_8_full_fixed_order | nll | -0.0103 | [-0.0364, +0.0176] | 0.4695 | 1 |
| fixed_12 | fixed_12_minus_fixed_8_full_fixed_order | ece | -0.0009 | [-0.0126, +0.0149] | 0.7313 | 1 |
| fixed_12 | fixed_12_minus_fixed_8_full_shuffle_order | top1 | +0.0102 | [-0.0037, +0.0228] | 0.1439 | 1 |
| fixed_12 | fixed_12_minus_fixed_8_full_shuffle_order | top3 | +0.0030 | [-0.0104, +0.0186] | 0.6753 | 1 |
| fixed_12 | fixed_12_minus_fixed_8_full_shuffle_order | nll | -0.0210 | [-0.0388, -0.0033] | 0.02997 | 0.4196 |
| fixed_12 | fixed_12_minus_fixed_8_full_shuffle_order | ece | -0.0093 | [-0.0193, +0.0106] | 0.6613 | 1 |
| early_stop | full_minus_context_only_fixed_order | top1 | +0.0295 | [-0.0011, +0.0601] | 0.06793 | 1 |
| early_stop | full_minus_context_only_fixed_order | top3 | +0.0481 | [+0.0312, +0.0667] | 0.001998 | 0.05594 |
| early_stop | full_minus_context_only_fixed_order | nll | -0.0505 | [-0.1101, +0.0098] | 0.1119 | 1 |
| early_stop | full_minus_context_only_fixed_order | ece | +0.0178 | [-0.0172, +0.0473] | 0.4476 | 1 |
| early_stop | full_minus_prefix_only_fixed_order | top1 | +0.0318 | [+0.0087, +0.0560] | 0.00999 | 0.1598 |
| early_stop | full_minus_prefix_only_fixed_order | top3 | +0.0697 | [+0.0414, +0.0971] | 0.001998 | 0.05594 |
| early_stop | full_minus_prefix_only_fixed_order | nll | -0.2918 | [-0.3680, -0.2292] | 0.001998 | 0.05594 |
| early_stop | full_minus_prefix_only_fixed_order | ece | +0.0108 | [-0.0148, +0.0321] | 0.5594 | 1 |
| early_stop | shuffle_minus_fixed_full_features | top1 | -0.0322 | [-0.0551, -0.0107] | 0.007992 | 0.1359 |
| early_stop | shuffle_minus_fixed_full_features | top3 | -0.0723 | [-0.0889, -0.0556] | 0.001998 | 0.05594 |
| early_stop | shuffle_minus_fixed_full_features | nll | +0.2034 | [+0.1466, +0.2589] | 0.001998 | 0.05594 |
| early_stop | shuffle_minus_fixed_full_features | ece | -0.0040 | [-0.0180, +0.0273] | 0.6853 | 1 |
| early_stop | full_minus_context_only_shuffle_order | top1 | +0.0348 | [+0.0198, +0.0521] | 0.001998 | 0.05594 |
| early_stop | full_minus_context_only_shuffle_order | top3 | +0.0402 | [+0.0119, +0.0698] | 0.001998 | 0.05594 |
| early_stop | full_minus_context_only_shuffle_order | nll | -0.0884 | [-0.1397, -0.0313] | 0.005994 | 0.1079 |
| early_stop | full_minus_context_only_shuffle_order | ece | +0.0112 | [-0.0040, +0.0307] | 0.1219 | 1 |
| early_stop | full_minus_prefix_only_shuffle_order | top1 | +0.0383 | [+0.0262, +0.0502] | 0.001998 | 0.05594 |
| early_stop | full_minus_prefix_only_shuffle_order | top3 | +0.0655 | [+0.0380, +0.0888] | 0.001998 | 0.05594 |
| early_stop | full_minus_prefix_only_shuffle_order | nll | -0.2825 | [-0.3123, -0.2419] | 0.001998 | 0.05594 |
| early_stop | full_minus_prefix_only_shuffle_order | ece | +0.0064 | [-0.0112, +0.0275] | 0.4515 | 1 |
| early_stop | early_stop_minus_fixed_8_full_fixed_order | top1 | +0.0091 | [-0.0041, +0.0196] | 0.1618 | 1 |
| early_stop | early_stop_minus_fixed_8_full_fixed_order | top3 | +0.0049 | [-0.0058, +0.0152] | 0.3596 | 1 |
| early_stop | early_stop_minus_fixed_8_full_fixed_order | nll | -0.0103 | [-0.0364, +0.0176] | 0.4695 | 1 |
| early_stop | early_stop_minus_fixed_8_full_fixed_order | ece | -0.0009 | [-0.0126, +0.0149] | 0.7313 | 1 |
| early_stop | early_stop_minus_fixed_8_full_shuffle_order | top1 | +0.0049 | [-0.0053, +0.0164] | 0.3936 | 1 |
| early_stop | early_stop_minus_fixed_8_full_shuffle_order | top3 | +0.0049 | [-0.0056, +0.0189] | 0.4895 | 1 |
| early_stop | early_stop_minus_fixed_8_full_shuffle_order | nll | -0.0128 | [-0.0318, +0.0025] | 0.1758 | 1 |
| early_stop | early_stop_minus_fixed_8_full_shuffle_order | ece | -0.0051 | [-0.0108, +0.0108] | 0.8811 | 1 |

## Series-macro 敏感性（schedule × aggregation 家族内 Holm）

| schedule | contrast | metric | Δ | 95% CI | raw p | Holm p |
| --- | --- | --- | ---: | --- | ---: | ---: |
| fixed_4 | full_minus_context_only_fixed_order | top1 | +0.0302 | [+0.0125, +0.0516] | 0.001998 | 0.05594 |
| fixed_4 | full_minus_context_only_fixed_order | top3 | +0.0163 | [+0.0040, +0.0290] | 0.01798 | 0.2338 |
| fixed_4 | full_minus_context_only_fixed_order | nll | -0.0031 | [-0.0621, +0.0597] | 0.9331 | 1 |
| fixed_4 | full_minus_context_only_fixed_order | ece | +0.0158 | [-0.0039, +0.0295] | 0.0979 | 0.8811 |
| fixed_4 | full_minus_prefix_only_fixed_order | top1 | +0.0344 | [+0.0127, +0.0549] | 0.001998 | 0.05594 |
| fixed_4 | full_minus_prefix_only_fixed_order | top3 | +0.0649 | [+0.0496, +0.0799] | 0.001998 | 0.05594 |
| fixed_4 | full_minus_prefix_only_fixed_order | nll | -0.1858 | [-0.2787, -0.0620] | 0.001998 | 0.05594 |
| fixed_4 | full_minus_prefix_only_fixed_order | ece | +0.0173 | [-0.0010, +0.0365] | 0.07792 | 0.7792 |
| fixed_4 | shuffle_minus_fixed_full_features | top1 | -0.0345 | [-0.0563, -0.0158] | 0.003996 | 0.06394 |
| fixed_4 | shuffle_minus_fixed_full_features | top3 | -0.0675 | [-0.0927, -0.0441] | 0.001998 | 0.05594 |
| fixed_4 | shuffle_minus_fixed_full_features | nll | +0.2146 | [+0.1335, +0.2791] | 0.001998 | 0.05594 |
| fixed_4 | shuffle_minus_fixed_full_features | ece | -0.0150 | [-0.0283, -0.0001] | 0.05195 | 0.6234 |
| fixed_4 | full_minus_context_only_shuffle_order | top1 | +0.0099 | [-0.0024, +0.0224] | 0.1379 | 1 |
| fixed_4 | full_minus_context_only_shuffle_order | top3 | +0.0092 | [-0.0170, +0.0283] | 0.3876 | 1 |
| fixed_4 | full_minus_context_only_shuffle_order | nll | -0.0198 | [-0.0530, +0.0146] | 0.3197 | 1 |
| fixed_4 | full_minus_context_only_shuffle_order | ece | +0.0107 | [-0.0068, +0.0272] | 0.2118 | 1 |
| fixed_4 | full_minus_prefix_only_shuffle_order | top1 | +0.0309 | [+0.0179, +0.0448] | 0.001998 | 0.05594 |
| fixed_4 | full_minus_prefix_only_shuffle_order | top3 | +0.0611 | [+0.0418, +0.0828] | 0.001998 | 0.05594 |
| fixed_4 | full_minus_prefix_only_shuffle_order | nll | -0.2212 | [-0.2524, -0.1884] | 0.001998 | 0.05594 |
| fixed_4 | full_minus_prefix_only_shuffle_order | ece | -0.0012 | [-0.0118, +0.0081] | 0.8731 | 1 |
| fixed_4 | fixed_4_minus_fixed_8_full_fixed_order | top1 | -0.0087 | [-0.0280, +0.0054] | 0.2757 | 1 |
| fixed_4 | fixed_4_minus_fixed_8_full_fixed_order | top3 | -0.0292 | [-0.0431, -0.0160] | 0.001998 | 0.05594 |
| fixed_4 | fixed_4_minus_fixed_8_full_fixed_order | nll | +0.0809 | [+0.0328, +0.1444] | 0.001998 | 0.05594 |
| fixed_4 | fixed_4_minus_fixed_8_full_fixed_order | ece | -0.0005 | [-0.0144, +0.0112] | 0.977 | 1 |
| fixed_4 | fixed_4_minus_fixed_8_full_shuffle_order | top1 | -0.0155 | [-0.0311, -0.0043] | 0.003996 | 0.06394 |
| fixed_4 | fixed_4_minus_fixed_8_full_shuffle_order | top3 | -0.0231 | [-0.0505, +0.0003] | 0.05594 | 0.6234 |
| fixed_4 | fixed_4_minus_fixed_8_full_shuffle_order | nll | +0.0841 | [+0.0503, +0.1201] | 0.001998 | 0.05594 |
| fixed_4 | fixed_4_minus_fixed_8_full_shuffle_order | ece | -0.0152 | [-0.0253, -0.0051] | 0.003996 | 0.06394 |
| fixed_8 | full_minus_context_only_fixed_order | top1 | +0.0344 | [+0.0187, +0.0495] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_context_only_fixed_order | top3 | +0.0443 | [+0.0305, +0.0595] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_context_only_fixed_order | nll | -0.0395 | [-0.0953, +0.0075] | 0.1439 | 0.4316 |
| fixed_8 | full_minus_context_only_fixed_order | ece | +0.0209 | [+0.0038, +0.0351] | 0.02398 | 0.1758 |
| fixed_8 | full_minus_prefix_only_fixed_order | top1 | +0.0238 | [+0.0007, +0.0491] | 0.04795 | 0.2398 |
| fixed_8 | full_minus_prefix_only_fixed_order | top3 | +0.0708 | [+0.0519, +0.0898] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_prefix_only_fixed_order | nll | -0.2668 | [-0.3507, -0.1888] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_prefix_only_fixed_order | ece | +0.0179 | [+0.0028, +0.0324] | 0.02198 | 0.1758 |
| fixed_8 | shuffle_minus_fixed_full_features | top1 | -0.0278 | [-0.0458, -0.0068] | 0.00999 | 0.08991 |
| fixed_8 | shuffle_minus_fixed_full_features | top3 | -0.0736 | [-0.0924, -0.0535] | 0.001998 | 0.03996 |
| fixed_8 | shuffle_minus_fixed_full_features | nll | +0.2114 | [+0.1663, +0.2576] | 0.001998 | 0.03996 |
| fixed_8 | shuffle_minus_fixed_full_features | ece | -0.0003 | [-0.0139, +0.0156] | 0.8931 | 0.8931 |
| fixed_8 | full_minus_context_only_shuffle_order | top1 | +0.0253 | [+0.0118, +0.0401] | 0.003996 | 0.03996 |
| fixed_8 | full_minus_context_only_shuffle_order | top3 | +0.0196 | [+0.0050, +0.0330] | 0.02198 | 0.1758 |
| fixed_8 | full_minus_context_only_shuffle_order | nll | -0.0913 | [-0.1293, -0.0504] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_context_only_shuffle_order | ece | +0.0138 | [-0.0018, +0.0265] | 0.08392 | 0.3357 |
| fixed_8 | full_minus_prefix_only_shuffle_order | top1 | +0.0441 | [+0.0271, +0.0608] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_prefix_only_shuffle_order | top3 | +0.0632 | [+0.0457, +0.0828] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_prefix_only_shuffle_order | nll | -0.2718 | [-0.3082, -0.2351] | 0.001998 | 0.03996 |
| fixed_8 | full_minus_prefix_only_shuffle_order | ece | +0.0089 | [-0.0031, +0.0224] | 0.1998 | 0.4316 |
| fixed_12 | full_minus_context_only_fixed_order | top1 | +0.0307 | [+0.0043, +0.0575] | 0.01199 | 0.1918 |
| fixed_12 | full_minus_context_only_fixed_order | top3 | +0.0462 | [+0.0300, +0.0644] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_context_only_fixed_order | nll | -0.0469 | [-0.1081, +0.0125] | 0.1179 | 1 |
| fixed_12 | full_minus_context_only_fixed_order | ece | +0.0171 | [+0.0000, +0.0336] | 0.04995 | 0.6494 |
| fixed_12 | full_minus_prefix_only_fixed_order | top1 | +0.0271 | [+0.0061, +0.0516] | 0.01998 | 0.2997 |
| fixed_12 | full_minus_prefix_only_fixed_order | top3 | +0.0651 | [+0.0422, +0.0891] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_prefix_only_fixed_order | nll | -0.2883 | [-0.3665, -0.2229] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_prefix_only_fixed_order | ece | +0.0126 | [-0.0094, +0.0363] | 0.3037 | 1 |
| fixed_12 | shuffle_minus_fixed_full_features | top1 | -0.0262 | [-0.0434, -0.0087] | 0.005994 | 0.1019 |
| fixed_12 | shuffle_minus_fixed_full_features | top3 | -0.0747 | [-0.0891, -0.0602] | 0.001998 | 0.05594 |
| fixed_12 | shuffle_minus_fixed_full_features | nll | +0.2000 | [+0.1445, +0.2469] | 0.001998 | 0.05594 |
| fixed_12 | shuffle_minus_fixed_full_features | ece | -0.0094 | [-0.0256, +0.0066] | 0.2398 | 1 |
| fixed_12 | full_minus_context_only_shuffle_order | top1 | +0.0389 | [+0.0231, +0.0568] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_context_only_shuffle_order | top3 | +0.0259 | [+0.0125, +0.0413] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_context_only_shuffle_order | nll | -0.1185 | [-0.1607, -0.0745] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_context_only_shuffle_order | ece | +0.0079 | [-0.0069, +0.0225] | 0.3137 | 1 |
| fixed_12 | full_minus_prefix_only_shuffle_order | top1 | +0.0387 | [+0.0255, +0.0528] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_prefix_only_shuffle_order | top3 | +0.0674 | [+0.0484, +0.0879] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_prefix_only_shuffle_order | nll | -0.2790 | [-0.3147, -0.2447] | 0.001998 | 0.05594 |
| fixed_12 | full_minus_prefix_only_shuffle_order | ece | +0.0040 | [-0.0102, +0.0200] | 0.5754 | 1 |
| fixed_12 | fixed_12_minus_fixed_8_full_fixed_order | top1 | +0.0097 | [-0.0031, +0.0201] | 0.1379 | 1 |
| fixed_12 | fixed_12_minus_fixed_8_full_fixed_order | top3 | +0.0054 | [-0.0063, +0.0167] | 0.3357 | 1 |
| fixed_12 | fixed_12_minus_fixed_8_full_fixed_order | nll | -0.0077 | [-0.0339, +0.0211] | 0.5874 | 1 |
| fixed_12 | fixed_12_minus_fixed_8_full_fixed_order | ece | -0.0004 | [-0.0157, +0.0137] | 0.981 | 1 |
| fixed_12 | fixed_12_minus_fixed_8_full_shuffle_order | top1 | +0.0113 | [-0.0021, +0.0231] | 0.08991 | 1 |
| fixed_12 | fixed_12_minus_fixed_8_full_shuffle_order | top3 | +0.0043 | [-0.0101, +0.0212] | 0.5894 | 1 |
| fixed_12 | fixed_12_minus_fixed_8_full_shuffle_order | nll | -0.0192 | [-0.0369, -0.0017] | 0.03996 | 0.5594 |
| fixed_12 | fixed_12_minus_fixed_8_full_shuffle_order | ece | -0.0095 | [-0.0211, +0.0027] | 0.1339 | 1 |
| early_stop | full_minus_context_only_fixed_order | top1 | +0.0286 | [-0.0002, +0.0575] | 0.05794 | 0.8112 |
| early_stop | full_minus_context_only_fixed_order | top3 | +0.0470 | [+0.0304, +0.0662] | 0.001998 | 0.05594 |
| early_stop | full_minus_context_only_fixed_order | nll | -0.0431 | [-0.1063, +0.0199] | 0.1938 | 1 |
| early_stop | full_minus_context_only_fixed_order | ece | +0.0200 | [+0.0007, +0.0417] | 0.03996 | 0.5994 |
| early_stop | full_minus_prefix_only_fixed_order | top1 | +0.0281 | [+0.0061, +0.0538] | 0.01798 | 0.2877 |
| early_stop | full_minus_prefix_only_fixed_order | top3 | +0.0675 | [+0.0422, +0.0932] | 0.001998 | 0.05594 |
| early_stop | full_minus_prefix_only_fixed_order | nll | -0.2883 | [-0.3672, -0.2229] | 0.001998 | 0.05594 |
| early_stop | full_minus_prefix_only_fixed_order | ece | +0.0126 | [-0.0091, +0.0364] | 0.2797 | 1 |
| early_stop | shuffle_minus_fixed_full_features | top1 | -0.0314 | [-0.0535, -0.0099] | 0.005994 | 0.1019 |
| early_stop | shuffle_minus_fixed_full_features | top3 | -0.0731 | [-0.0906, -0.0566] | 0.001998 | 0.05594 |
| early_stop | shuffle_minus_fixed_full_features | nll | +0.2084 | [+0.1484, +0.2636] | 0.001998 | 0.05594 |
| early_stop | shuffle_minus_fixed_full_features | ece | -0.0054 | [-0.0218, +0.0111] | 0.5554 | 1 |
| early_stop | full_minus_context_only_shuffle_order | top1 | +0.0349 | [+0.0207, +0.0514] | 0.001998 | 0.05594 |
| early_stop | full_minus_context_only_shuffle_order | top3 | +0.0403 | [+0.0140, +0.0689] | 0.001998 | 0.05594 |
| early_stop | full_minus_context_only_shuffle_order | nll | -0.0831 | [-0.1322, -0.0297] | 0.001998 | 0.05594 |
| early_stop | full_minus_context_only_shuffle_order | ece | +0.0113 | [-0.0012, +0.0241] | 0.07393 | 0.961 |
| early_stop | full_minus_prefix_only_shuffle_order | top1 | +0.0366 | [+0.0238, +0.0493] | 0.001998 | 0.05594 |
| early_stop | full_minus_prefix_only_shuffle_order | top3 | +0.0641 | [+0.0380, +0.0875] | 0.001998 | 0.05594 |
| early_stop | full_minus_prefix_only_shuffle_order | nll | -0.2755 | [-0.3101, -0.2318] | 0.001998 | 0.05594 |
| early_stop | full_minus_prefix_only_shuffle_order | ece | +0.0088 | [-0.0081, +0.0270] | 0.3417 | 1 |
| early_stop | early_stop_minus_fixed_8_full_fixed_order | top1 | +0.0097 | [-0.0031, +0.0201] | 0.1379 | 1 |
| early_stop | early_stop_minus_fixed_8_full_fixed_order | top3 | +0.0054 | [-0.0063, +0.0167] | 0.3357 | 1 |
| early_stop | early_stop_minus_fixed_8_full_fixed_order | nll | -0.0077 | [-0.0339, +0.0211] | 0.5874 | 1 |
| early_stop | early_stop_minus_fixed_8_full_fixed_order | ece | -0.0004 | [-0.0157, +0.0137] | 0.981 | 1 |
| early_stop | early_stop_minus_fixed_8_full_shuffle_order | top1 | +0.0061 | [-0.0043, +0.0177] | 0.2897 | 1 |
| early_stop | early_stop_minus_fixed_8_full_shuffle_order | top3 | +0.0059 | [-0.0057, +0.0210] | 0.4595 | 1 |
| early_stop | early_stop_minus_fixed_8_full_shuffle_order | nll | -0.0108 | [-0.0298, +0.0031] | 0.2238 | 1 |
| early_stop | early_stop_minus_fixed_8_full_shuffle_order | ece | -0.0055 | [-0.0177, +0.0043] | 0.3776 | 1 |

## 解释边界

- 对比方向恒为 treatment − control；Top-1/Top-3 越高越好，NLL/ECE 越低越好。
- ECE 为 10 个等宽 bin 的 top-class ECE；micro 在重抽样内重算，series-macro 先逐 series 重算再等权平均。
- bootstrap 每次先抽 model seed，再在每个抽中的 seed 内独立抽整 series；同家族各 arm/metric 共用 draws。
- smoke / override 只验证运行层与产物，不构成确认性证据。
- 所有 cell 共用同一 V4 NOV_BLIND 留出队列与 8 个 series；这是机制消融，不是独立外部验证，不能替代 P2 未来窗复验。
- `context_only` 只移除显式有序 prefix 与长度信号，pooled context 中的 step/pick 计数与角色聚合仍保留，不能解释为“完全无前缀信息”。
- 指标衡量教练动作一致性与概率质量，不是胜率或线上因果增益。
