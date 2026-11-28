# P1 冷启动因子拆分

> 状态：`non_confirmatory_override`；同一 2026-11 盲测 cohort。

## 预注册与预算

- 真正 cold：当前动作空间内，独立 `day` 精度上线日期**严格晚于 2026-09-01**，且置信度 ≥ 0.5；当前仅 hero 138。缺失日期、`first_year`、proxy first-use 均不算。
- 五臂共同预算：512 tasks、batch=32、1 epochs、实际 16 optimizer updates（含尾批；floor=16 仅辅助）。固定 canonical 顺序、`shuffle_train=False`、seeds 42。
- recent-upweight 删最老 64 个任务，并把已存在的最新 64 个任务重复一次（不是独立新增近期标签）；cold-only / matched-old-only 各增补 c=31 个extension 标签任务并裁最老 c 个非目标任务；full-extension 分层抽样到共同预算。
- 本次 smoke/override 未运行 raw full-extension 描述性臂。

## Cohort 与功效

- 全 cohort：n=880，series=8。
- 真正 cold 子集：n=10，series=7。
- 预注册最小门槛：n≥8 且 series≥8。

**主比较结论：non-confirmatory smoke/override run: artifacts validate the pipeline only; no confirmatory scientific claim is permitted.**

## 主终点：cold 子集 micro Top-3

- `cold_only − matched_old_only`：Δ=+0.0000，95% series-cluster bootstrap CI=[+0.0000, +0.0000]，raw p=1，Holm p=1。
- n=10，series=7，seeds=1，bootstrap=100。

## 各臂指标（跨 seed 均值 ± 样本 SD）

### 全 cohort micro

| arm | n | Top-3 | Top-1 | NLL↓ | ECE↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 880 | 0.0693 ± 0.0000 | 0.0261 ± 0.0000 | 4.9898 ± 0.0000 | 0.0596 ± 0.0000 |
| cold_only | 880 | 0.0682 ± 0.0000 | 0.0239 ± 0.0000 | 4.9854 ± 0.0000 | 0.0629 ± 0.0000 |
| full_extension | 880 | 0.0648 ± 0.0000 | 0.0261 ± 0.0000 | 4.9979 ± 0.0000 | 0.0585 ± 0.0000 |
| matched_old_only | 880 | 0.0693 ± 0.0000 | 0.0239 ± 0.0000 | 4.9828 ± 0.0000 | 0.0628 ± 0.0000 |
| recent_only | 880 | 0.0648 ± 0.0000 | 0.0216 ± 0.0000 | 4.9799 ± 0.0000 | 0.0653 ± 0.0000 |

### cold 子集 micro

| arm | n | Top-3 | Top-1 | NLL↓ | ECE↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 10 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 5.5326 ± 0.0000 | 0.1039 ± 0.0000 |
| cold_only | 10 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 5.4925 ± 0.0000 | 0.1065 ± 0.0000 |
| full_extension | 10 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 5.5373 ± 0.0000 | 0.0997 ± 0.0000 |
| matched_old_only | 10 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 5.5660 ± 0.0000 | 0.1070 ± 0.0000 |
| recent_only | 10 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 5.7018 ± 0.0000 | 0.1141 ± 0.0000 |

## 确认性对比（micro；各 cohort 家族内 Holm）

| scope | contrast | metric | Δ | 95% CI | raw p | Holm p | 方向有利 |
| --- | --- | --- | ---: | --- | ---: | ---: | --- |
| cold | cold_only_minus_matched_old_only | top3 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 | 否 |
| cold | cold_only_minus_matched_old_only | top1 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 | 否 |
| cold | cold_only_minus_matched_old_only | nll | -0.0734 | [-0.0782, -0.0678] | 0.0198 | 0.2376 | 是 |
| cold | cold_only_minus_matched_old_only | ece | -0.0005 | [-0.0014, +0.0014] | 0.4554 | 1 | 是 |
| cold | recent_only_minus_baseline | top3 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 | 否 |
| cold | recent_only_minus_baseline | top1 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 | 否 |
| cold | recent_only_minus_baseline | nll | +0.1692 | [+0.1246, +0.2022] | 0.0198 | 0.2376 | 否 |
| cold | recent_only_minus_baseline | ece | +0.0102 | [+0.0014, +0.0238] | 0.0198 | 0.2376 | 否 |
| cold | full_extension_minus_baseline | top3 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 | 否 |
| cold | full_extension_minus_baseline | top1 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 | 否 |
| cold | full_extension_minus_baseline | nll | +0.0047 | [-0.0217, +0.0347] | 0.6931 | 1 | 否 |
| cold | full_extension_minus_baseline | ece | -0.0042 | [-0.0061, -0.0015] | 0.0198 | 0.2376 | 是 |
| all | cold_only_minus_matched_old_only | top3 | -0.0011 | [-0.0028, +0.0000] | 0.6535 | 1 | 否 |
| all | cold_only_minus_matched_old_only | top1 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 | 否 |
| all | cold_only_minus_matched_old_only | nll | +0.0026 | [+0.0020, +0.0032] | 0.0198 | 0.2376 | 否 |
| all | cold_only_minus_matched_old_only | ece | +0.0000 | [-0.0001, +0.0001] | 0.4356 | 1 | 否 |
| all | recent_only_minus_baseline | top3 | -0.0045 | [-0.0089, +0.0000] | 0.1386 | 0.9703 | 否 |
| all | recent_only_minus_baseline | top1 | -0.0045 | [-0.0083, -0.0022] | 0.0198 | 0.2376 | 否 |
| all | recent_only_minus_baseline | nll | -0.0098 | [-0.0129, -0.0055] | 0.0198 | 0.2376 | 是 |
| all | recent_only_minus_baseline | ece | +0.0057 | [+0.0034, +0.0095] | 0.0198 | 0.2376 | 否 |
| all | full_extension_minus_baseline | top3 | -0.0045 | [-0.0164, +0.0063] | 0.5545 | 1 | 否 |
| all | full_extension_minus_baseline | top1 | +0.0000 | [-0.0023, +0.0028] | 1 | 1 | 否 |
| all | full_extension_minus_baseline | nll | +0.0081 | [+0.0004, +0.0153] | 0.0396 | 0.3168 | 否 |
| all | full_extension_minus_baseline | ece | -0.0010 | [-0.0040, +0.0013] | 0.7327 | 1 | 是 |

## Series-macro 敏感性

每个 series 先计算指标，再对 series 等权平均；ECE 先在 series 内按 10 个等宽 bin计算，再 macro 平均。Holm 家族与 micro 分开。

| scope | contrast | metric | Δ | 95% CI | raw p | Holm p |
| --- | --- | --- | ---: | --- | ---: | ---: |
| cold | cold_only_minus_matched_old_only | top3 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| cold | cold_only_minus_matched_old_only | top1 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| cold | cold_only_minus_matched_old_only | nll | -0.0733 | [-0.0788, -0.0661] | 0.0198 | 0.2376 |
| cold | cold_only_minus_matched_old_only | ece | -0.0001 | [-0.0012, +0.0017] | 0.8713 | 1 |
| cold | recent_only_minus_baseline | top3 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| cold | recent_only_minus_baseline | top1 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| cold | recent_only_minus_baseline | nll | +0.1574 | [+0.1228, +0.1925] | 0.0198 | 0.2376 |
| cold | recent_only_minus_baseline | ece | +0.0077 | [+0.0013, +0.0189] | 0.0198 | 0.2376 |
| cold | full_extension_minus_baseline | top3 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| cold | full_extension_minus_baseline | top1 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| cold | full_extension_minus_baseline | nll | +0.0081 | [-0.0255, +0.0408] | 0.5941 | 1 |
| cold | full_extension_minus_baseline | ece | -0.0037 | [-0.0059, -0.0012] | 0.0198 | 0.2376 |
| all | cold_only_minus_matched_old_only | top3 | -0.0010 | [-0.0026, +0.0000] | 0.6535 | 1 |
| all | cold_only_minus_matched_old_only | top1 | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| all | cold_only_minus_matched_old_only | nll | +0.0026 | [+0.0019, +0.0032] | 0.0198 | 0.2376 |
| all | cold_only_minus_matched_old_only | ece | +0.0000 | [-0.0000, +0.0001] | 0.4356 | 1 |
| all | recent_only_minus_baseline | top3 | -0.0052 | [-0.0104, +0.0000] | 0.1386 | 0.9703 |
| all | recent_only_minus_baseline | top1 | -0.0047 | [-0.0083, -0.0021] | 0.0198 | 0.2376 |
| all | recent_only_minus_baseline | nll | -0.0096 | [-0.0129, -0.0051] | 0.0198 | 0.2376 |
| all | recent_only_minus_baseline | ece | +0.0057 | [+0.0029, +0.0094] | 0.0198 | 0.2376 |
| all | full_extension_minus_baseline | top3 | -0.0057 | [-0.0198, +0.0068] | 0.5149 | 1 |
| all | full_extension_minus_baseline | top1 | +0.0000 | [-0.0021, +0.0026] | 1 | 1 |
| all | full_extension_minus_baseline | nll | +0.0083 | [+0.0012, +0.0154] | 0.0396 | 0.3168 |
| all | full_extension_minus_baseline | ece | -0.0016 | [-0.0045, +0.0012] | 0.396 | 1 |

## 解释边界

- Top-3 / Top-1 越高越好；NLL / ECE 越低越好。对比方向始终是 treatment − control。
- bootstrap 每次对整 series 有放回抽样，各 seed 使用同一组 series draws，再对固定 seed 的 delta 取均值。
- ECE 的 bootstrap 在重抽样内重新计算，不把 ECE 当逐决策可加损失。
- 若 cold 子集未达到预注册最小 n/series，只能报告 underpowered 与 CI，不得把不显著解释成“无机制”。
- 本实验度量教练动作一致性/概率质量，不是胜率或线上因果增益。
- 不读取、不拟合 A01；避免依赖正在修复的 runner baseline fallback。
