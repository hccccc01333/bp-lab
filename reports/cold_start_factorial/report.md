# P1 冷启动因子拆分

> 状态：`pre_registered`；同一 2026-11 盲测 cohort。

## 预注册与预算

- 真正 cold：当前动作空间内，独立 `day` 精度上线日期**严格晚于 2026-09-01**，且置信度 ≥ 0.5；当前仅 hero 138。缺失日期、`first_year`、proxy first-use 均不算。
- 五臂共同预算：44,188 tasks、batch=32、8 epochs、实际 11,048 optimizer updates（含尾批；floor=11,040 仅辅助）。固定 canonical 顺序、`shuffle_train=False`、seeds 42, 43, 44。
- recent-upweight 删最老 3,660 个任务，并把已存在的最新 3,660 个任务重复一次（不是独立新增近期标签）；cold-only / matched-old-only 各增补 c=31 个extension 标签任务并裁最老 c 个非目标任务；full-extension 分层抽样到共同预算。
- raw full-extension（47,848 tasks / 11,968 updates）仅描述性敏感性，不进入确认性对比或 Holm 家族。

## Cohort 与功效

- 全 cohort：n=880，series=8。
- 真正 cold 子集：n=10，series=7。
- 预注册最小门槛：n≥8 且 series≥8。

**主比较结论：underpowered: cold subset has n=10 decisions across 7 series; pre-registered minima are n>=8 and series>=8. Report the estimate/CI, but do not claim 'no mechanism' or a confirmatory effect.**

## 主终点：cold 子集 micro Top-3

- `cold_only − matched_old_only`：Δ=+0.0000，95% series-cluster bootstrap CI=[+0.0000, +0.0000]，raw p=1，Holm p=1。
- n=10，series=7，seeds=3，bootstrap=2000。

## 各臂指标（跨 seed 均值 ± 样本 SD）

### 全 cohort micro

| arm | n | Top-3 | Top-1 | NLL↓ | ECE↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 880 | 0.4292 ± 0.0024 | 0.2129 ± 0.0223 | 3.1514 ± 0.0228 | 0.0484 ± 0.0265 |
| cold_only | 880 | 0.4178 ± 0.0133 | 0.2152 ± 0.0252 | 3.0643 ± 0.0168 | 0.0455 ± 0.0302 |
| full_extension | 880 | 0.4557 ± 0.0080 | 0.2485 ± 0.0017 | 2.8666 ± 0.0190 | 0.0374 ± 0.0066 |
| matched_old_only | 880 | 0.4216 ± 0.0060 | 0.2155 ± 0.0183 | 3.1465 ± 0.0297 | 0.0486 ± 0.0165 |
| raw_full_extension | 880 | 0.4682 ± 0.0023 | 0.2538 ± 0.0073 | 2.8376 ± 0.0118 | 0.0392 ± 0.0097 |
| recent_only | 880 | 0.4261 ± 0.0123 | 0.2159 ± 0.0108 | 3.1406 ± 0.0082 | 0.0529 ± 0.0129 |

### cold 子集 micro

| arm | n | Top-3 | Top-1 | NLL↓ | ECE↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 10 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 15.2898 ± 0.5176 | 0.2178 ± 0.0356 |
| cold_only | 10 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 7.6028 ± 1.0478 | 0.2125 ± 0.0330 |
| full_extension | 10 | 0.0333 ± 0.0577 | 0.0333 ± 0.0577 | 4.7692 ± 0.0603 | 0.1860 ± 0.0140 |
| matched_old_only | 10 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 14.6607 ± 0.3416 | 0.2164 ± 0.0336 |
| raw_full_extension | 10 | 0.0667 ± 0.1155 | 0.0333 ± 0.0577 | 4.5445 ± 0.1207 | 0.1619 ± 0.0550 |
| recent_only | 10 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 16.0394 ± 1.3504 | 0.1945 ± 0.0217 |

## 确认性对比（micro；各 cohort 家族内 Holm）

| scope | contrast | metric | Δ | 95% CI | raw p | Holm p | 方向有利 |
| --- | --- | --- | ---: | --- | ---: | ---: | --- |
| cold | cold_only_minus_matched_old_only | top3 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 | 否 |
| cold | cold_only_minus_matched_old_only | top1 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 | 否 |
| cold | cold_only_minus_matched_old_only | nll | -7.0579 | [-7.4404, -6.5991] | 0.0009995 | 0.01199 | 是 |
| cold | cold_only_minus_matched_old_only | ece | -0.0039 | [-0.0092, +0.0017] | 0.1779 | 1 | 是 |
| cold | recent_only_minus_baseline | top3 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 | 否 |
| cold | recent_only_minus_baseline | top1 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 | 否 |
| cold | recent_only_minus_baseline | nll | +0.7496 | [+0.3012, +1.3587] | 0.0009995 | 0.01199 | 否 |
| cold | recent_only_minus_baseline | ece | -0.0233 | [-0.0453, +0.0010] | 0.07096 | 0.6387 | 是 |
| cold | full_extension_minus_baseline | top3 | +0.0333 | [+0.0000, +0.1250] | 0.7036 | 1 | 是 |
| cold | full_extension_minus_baseline | top1 | +0.0333 | [+0.0000, +0.1250] | 0.7036 | 1 | 是 |
| cold | full_extension_minus_baseline | nll | -10.5207 | [-11.1399, -9.7333] | 0.0009995 | 0.01199 | 是 |
| cold | full_extension_minus_baseline | ece | -0.0318 | [-0.0602, +0.0523] | 0.3648 | 1 | 是 |
| all | cold_only_minus_matched_old_only | top3 | -0.0038 | [-0.0098, +0.0017] | 0.1999 | 1 | 否 |
| all | cold_only_minus_matched_old_only | top1 | -0.0004 | [-0.0072, +0.0072] | 0.9565 | 1 | 否 |
| all | cold_only_minus_matched_old_only | nll | -0.0821 | [-0.1108, -0.0515] | 0.0009995 | 0.01199 | 是 |
| all | cold_only_minus_matched_old_only | ece | -0.0031 | [-0.0095, +0.0117] | 0.9835 | 1 | 是 |
| all | recent_only_minus_baseline | top3 | -0.0030 | [-0.0163, +0.0114] | 0.6457 | 1 | 否 |
| all | recent_only_minus_baseline | top1 | +0.0030 | [-0.0123, +0.0163] | 0.6717 | 1 | 是 |
| all | recent_only_minus_baseline | nll | -0.0108 | [-0.0308, +0.0105] | 0.3038 | 1 | 是 |
| all | recent_only_minus_baseline | ece | +0.0045 | [-0.0104, +0.0176] | 0.5757 | 1 | 否 |
| all | full_extension_minus_baseline | top3 | +0.0265 | [+0.0007, +0.0529] | 0.04698 | 0.4228 | 是 |
| all | full_extension_minus_baseline | top1 | +0.0356 | [+0.0228, +0.0486] | 0.0009995 | 0.01199 | 是 |
| all | full_extension_minus_baseline | nll | -0.2848 | [-0.3299, -0.2399] | 0.0009995 | 0.01199 | 是 |
| all | full_extension_minus_baseline | ece | -0.0110 | [-0.0203, +0.0044] | 0.2299 | 1 | 是 |

## Series-macro 敏感性

每个 series 先计算指标，再对 series 等权平均；ECE 先在 series 内按 10 个等宽 bin计算，再 macro 平均。Holm 家族与 micro 分开。

| scope | contrast | metric | Δ | 95% CI | raw p | Holm p |
| --- | --- | --- | ---: | --- | ---: | ---: |
| cold | cold_only_minus_matched_old_only | top3 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| cold | cold_only_minus_matched_old_only | top1 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| cold | cold_only_minus_matched_old_only | nll | -6.9678 | [-7.3208, -6.6244] | 0.0009995 | 0.01199 |
| cold | cold_only_minus_matched_old_only | ece | -0.0051 | [-0.0100, +0.0003] | 0.06597 | 0.5937 |
| cold | recent_only_minus_baseline | top3 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| cold | recent_only_minus_baseline | top1 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| cold | recent_only_minus_baseline | nll | +0.8113 | [+0.2476, +1.5076] | 0.001999 | 0.01999 |
| cold | recent_only_minus_baseline | ece | -0.0161 | [-0.0383, +0.0036] | 0.1149 | 0.9195 |
| cold | full_extension_minus_baseline | top3 | +0.0476 | [+0.0000, +0.1429] | 0.7036 | 1 |
| cold | full_extension_minus_baseline | top1 | +0.0476 | [+0.0000, +0.1429] | 0.7036 | 1 |
| cold | full_extension_minus_baseline | nll | -10.3402 | [-10.9839, -9.6342] | 0.0009995 | 0.01199 |
| cold | full_extension_minus_baseline | ece | +0.0115 | [-0.0285, +0.0763] | 0.7206 | 1 |
| all | cold_only_minus_matched_old_only | top3 | -0.0030 | [-0.0090, +0.0028] | 0.3158 | 1 |
| all | cold_only_minus_matched_old_only | top1 | +0.0000 | [-0.0069, +0.0073] | 0.9885 | 1 |
| all | cold_only_minus_matched_old_only | nll | -0.0835 | [-0.1097, -0.0544] | 0.0009995 | 0.01199 |
| all | cold_only_minus_matched_old_only | ece | +0.0027 | [-0.0058, +0.0120] | 0.5707 | 1 |
| all | recent_only_minus_baseline | top3 | -0.0026 | [-0.0175, +0.0136] | 0.7166 | 1 |
| all | recent_only_minus_baseline | top1 | +0.0040 | [-0.0108, +0.0165] | 0.5677 | 1 |
| all | recent_only_minus_baseline | nll | -0.0089 | [-0.0289, +0.0124] | 0.4038 | 1 |
| all | recent_only_minus_baseline | ece | +0.0077 | [-0.0015, +0.0195] | 0.1379 | 1 |
| all | full_extension_minus_baseline | top3 | +0.0260 | [+0.0017, +0.0507] | 0.02499 | 0.2249 |
| all | full_extension_minus_baseline | top1 | +0.0377 | [+0.0236, +0.0505] | 0.0009995 | 0.01199 |
| all | full_extension_minus_baseline | nll | -0.2799 | [-0.3243, -0.2378] | 0.0009995 | 0.01199 |
| all | full_extension_minus_baseline | ece | +0.0019 | [-0.0044, +0.0090] | 0.6177 | 1 |

## 解释边界

- Top-3 / Top-1 越高越好；NLL / ECE 越低越好。对比方向始终是 treatment − control。
- bootstrap 每次对整 series 有放回抽样，各 seed 使用同一组 series draws，再对固定 seed 的 delta 取均值。
- ECE 的 bootstrap 在重抽样内重新计算，不把 ECE 当逐决策可加损失。
- 若 cold 子集未达到预注册最小 n/series，只能报告 underpowered 与 CI，不得把不显著解释成“无机制”。
- 本实验度量教练动作一致性/概率质量，不是胜率或线上因果增益。
- 不读取、不拟合 A01；避免依赖正在修复的 runner baseline fallback。
