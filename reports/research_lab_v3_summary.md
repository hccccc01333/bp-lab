# Research Lab V3 — 正式实验结果

> 仅汇总已完整归档的逐种子结果；缺失单元格写 `—`。 Top-3 为主指标；`Δ` 为相对同起点 A01 的配对差值。 CI 为逐种子系列聚类 bootstrap；跨种子均值只是描述量。

| origin | 模型 | Top-3 均值±sd | Δ vs A01 | 正且 CI 不含 0 的种子 | 判定 |
| --- | --- | ---: | ---: | :---: | --- |
| R1 | A01 Frequency / Markov | 0.2892 ± 0.0000 | — | 0/3 | supports_improvement:3 |
| R1 | A02 LightGBM Ranking | 0.3339 ± 0.0092 | 0.0433 | 3/3 | supports_improvement:3 |
| R1 | A03 Hero Embedding + Linear | 0.0995 ± 0.0145 | -0.1860 | 0/3 | no_gain:3 |
| R1 | A04 Two-Tower | 0.1907 ± 0.0162 | -0.0976 | 0/3 | no_gain:3 |
| R1 | A05 Transformer | 0.4099 ± 0.0151 | 0.1237 | 3/3 | supports_improvement:3 |
| R2 | A01 Frequency / Markov | 0.2622 ± 0.0000 | — | 0/3 | supports_improvement:3 |
| R2 | A02 LightGBM Ranking | 0.3353 ± 0.0106 | 0.0712 | 3/3 | supports_improvement:3 |
| R2 | A03 Hero Embedding + Linear | 0.1197 ± 0.0133 | -0.1405 | 0/3 | no_gain:3 |
| R2 | A04 Two-Tower | 0.2157 ± 0.0193 | -0.0489 | 0/3 | no_gain:3 |
| R2 | A05 Transformer | 0.3847 ± 0.0015 | 0.1224 | 3/3 | supports_improvement:3 |
| R3 | A01 Frequency / Markov | 0.2795 ± 0.0000 | — | 0/3 | insufficient_evidence:3 |
| R3 | A02 LightGBM Ranking | 0.3470 ± 0.0109 | 0.0672 | 3/3 | insufficient_evidence:3 |
| R3 | A03 Hero Embedding + Linear | 0.1034 ± 0.0245 | -0.1770 | 0/3 | insufficient_evidence:3 |
| R3 | A04 Two-Tower | 0.2355 ± 0.0245 | -0.0465 | 0/3 | insufficient_evidence:3 |
| R3 | A05 Transformer | 0.4000 ± 0.0182 | 0.1215 | 3/3 | insufficient_evidence:3 |
| FINAL | A01 Frequency / Markov | 0.2933 ± 0.0000 | — | 0/3 | supports_improvement:3 |
| FINAL | A02 LightGBM Ranking | 0.3441 ± 0.0056 | 0.0473 | 3/3 | supports_improvement:3 |
| FINAL | A03 Hero Embedding + Linear | 0.1142 ± 0.0210 | -0.1758 | 0/3 | no_gain:3 |
| FINAL | A04 Two-Tower | 0.2478 ± 0.0159 | -0.0451 | 0/3 | no_gain:3 |
| FINAL | A05 Transformer | 0.4361 ± 0.0100 | 0.1420 | 3/3 | supports_improvement:3 |
| BLIND | A01 Frequency / Markov | 0.2818 ± 0.0000 | — | 0/3 | supports_improvement:3 |
| BLIND | A02 LightGBM Ranking | 0.2330 ± 0.0075 | -0.0516 | 0/3 | no_gain:3 |
| BLIND | A03 Hero Embedding + Linear | 0.1087 ± 0.0247 | -0.1738 | 0/3 | no_gain:3 |
| BLIND | A04 Two-Tower | 0.2508 ± 0.0122 | -0.0363 | 0/3 | no_gain:3 |
| BLIND | A05 Transformer | 0.4292 ± 0.0024 | 0.1450 | 3/3 | supports_improvement:3 |

## 预注册判定：A02 是否稳定

- 结论：**insufficient_evidence**
- BLIND: mean delta -0.0516 not positive

- A06：仍为 `pending_reproduction`（缺 prematch 归档、阵容映射、checkpoint 训练有效性证明），排行榜写 `—`。
- 英雄级语料 8 变体使用 A01 carrier，只能互相比较，不可与 A02 等算法混排。
