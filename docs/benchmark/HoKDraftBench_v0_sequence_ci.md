# HoKDraftBench v0 — T03 Sequence CIs & Bootstrap Method (internal)
# HoKDraftBench v0 — T03 序列指标 CI 与 bootstrap 方法学(内部)

> 状态 / Status: 内部仪器自检,**不是排行榜**。所有数值为行为保真度。
> 生成时间 / Generated: 2026-11-28T11:24:09.681004+00:00; bootstrap 5000 次,按 series 聚类。

## T03 序列指标聚类 CI / Clustered CIs

### `uniform_legal`

| metric | mean | 95% CI (cluster) |
|---|---:|---|
| full_match | 0.0000 | [0.0000, 0.0000] |
| prefix_len | 0.0000 | [0.0000, 0.0000] |
| prefix_frac | 0.0000 | [0.0000, 0.0000] |
| prefix_match_rate | 0.0094 | [0.0066, 0.0125] |
| expert_legal_rate | 0.9385 | [0.9323, 0.9448] |
| top1 | 0.0094 | [0.0066, 0.0125] |
| top3 | 0.0236 | [0.0201, 0.0274] |
| nll | 4.7512 | [4.7456, 4.7582] |
| candidate_coverage | 0.8724 | [0.8676, 0.8783] |

### `meta_prior`

| metric | mean | 95% CI (cluster) |
|---|---:|---|
| full_match | 0.0000 | [0.0000, 0.0000] |
| prefix_len | 0.0764 | [0.0278, 0.1319] |
| prefix_frac | 0.0038 | [0.0014, 0.0066] |
| prefix_match_rate | 0.0292 | [0.0229, 0.0361] |
| expert_legal_rate | 0.8361 | [0.8260, 0.8465] |
| top1 | 0.0292 | [0.0229, 0.0361] |
| top3 | 0.0944 | [0.0854, 0.1031] |
| nll | 4.6718 | [4.6648, 4.6798] |
| candidate_coverage | 0.8772 | [0.8730, 0.8827] |

### `recent_window_prior`

| metric | mean | 95% CI (cluster) |
|---|---:|---|
| full_match | 0.0000 | [0.0000, 0.0000] |
| prefix_len | 0.1597 | [0.0623, 0.2778] |
| prefix_frac | 0.0080 | [0.0031, 0.0139] |
| prefix_match_rate | 0.0771 | [0.0677, 0.0868] |
| expert_legal_rate | 0.7601 | [0.7486, 0.7715] |
| top1 | 0.0771 | [0.0677, 0.0868] |
| top3 | 0.1875 | [0.1722, 0.2017] |
| nll | 3.9393 | [3.9167, 3.9652] |
| candidate_coverage | 0.8827 | [0.8786, 0.8877] |

### `coach_imitation_surrogate`

| metric | mean | 95% CI (cluster) |
|---|---:|---|
| full_match | 0.0000 | [0.0000, 0.0000] |
| prefix_len | 0.1667 | [0.0833, 0.2639] |
| prefix_frac | 0.0083 | [0.0042, 0.0132] |
| prefix_match_rate | 0.0542 | [0.0472, 0.0615] |
| expert_legal_rate | 0.8094 | [0.7983, 0.8208] |
| top1 | 0.0542 | [0.0472, 0.0615] |
| top3 | 0.1139 | [0.1014, 0.1264] |
| nll | 4.5168 | [4.4763, 4.5578] |
| candidate_coverage | 0.8781 | [0.8739, 0.8834] |

## Bootstrap 方法学对照 / Methodology contrast

配对量:`recent_window_prior.top3 - uniform_legal.top3`,n=576 局。

| scheme | Δ | 95% CI | CI 宽度 | 用于协议判定? |
|---|---:|---|---:|---|
| `iid` | 0.1722 | [0.1556, 0.1896] | 0.0340 | no (contrast) |
| `cluster` | 0.1722 | [0.1361, 0.1986] | 0.0625 | yes (§5.5) |
| `block_time` | 0.1722 | [0.1427, 0.2035] | 0.0608 | no (contrast) |

逐决策 bootstrap 的 CI 宽度为聚类的 **0.54×**(更窄 → 低估不确定性,印证 §5.5 聚类纪律)。

## 边界 / Boundaries

- 序列指标 CI 按 series 聚类,与逐决策 bootstrap 不可混算。
- 完全匹配率对全部基线均值与 CI 上界均为 0 是负结果,不因加 CI 变成正结果。
- 逐手顺序来自 `build_sequence` 模板重建(`order_source=reconstructed_from_sets`);
  真顺序口径见 [forward 报告](HoKDraftBench_v0_forward.md)。

协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。
