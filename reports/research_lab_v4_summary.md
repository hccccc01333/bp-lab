# Research Lab V4 — 正式实验结果

> 仅汇总已完整归档的逐种子结果；缺失单元格写 `—`。 Top-3 为主指标；`Δ` 为相对同起点 A01 的配对差值。 CI 为逐种子系列聚类 bootstrap；跨种子均值只是描述量。

| origin | 模型 | Top-3 均值±sd | Δ vs A01 | 正且 CI 不含 0 的种子 | 判定 |
| --- | --- | ---: | ---: | :---: | --- |
| R1 | A01 Frequency / Markov | 0.2887 ± 0.0000 | — | 0/3 | supports_improvement:3 |
| R1 | A02 LightGBM Ranking | 0.2578 ± 0.0198 | -0.0309 | 0/3 | no_gain:3 |
| R1 | A03 Hero Embedding + Linear | 0.0995 ± 0.0145 | -0.1857 | 0/3 | no_gain:3 |
| R1 | A04 Two-Tower | 0.1956 ± 0.0154 | -0.0923 | 0/3 | no_gain:3 |
| R1 | A05 Transformer | 0.4099 ± 0.0151 | 0.1240 | 3/3 | supports_improvement:3 |
| R2 | A01 Frequency / Markov | 0.2622 ± 0.0000 | — | 0/3 | supports_improvement:3 |
| R2 | A02 LightGBM Ranking | 0.2040 ± 0.0078 | -0.0596 | 0/3 | no_gain:3 |
| R2 | A03 Hero Embedding + Linear | 0.1197 ± 0.0133 | -0.1406 | 0/3 | no_gain:3 |
| R2 | A04 Two-Tower | 0.2150 ± 0.0209 | -0.0497 | 0/3 | no_gain:3 |
| R2 | A05 Transformer | 0.3847 ± 0.0015 | 0.1223 | 3/3 | supports_improvement:3 |
| R3 | A01 Frequency / Markov | 0.2756 ± 0.0000 | — | 0/3 | insufficient_evidence:3 |
| R3 | A02 LightGBM Ranking | 0.2406 ± 0.0045 | -0.0344 | 0/3 | insufficient_evidence:3 |
| R3 | A03 Hero Embedding + Linear | 0.1034 ± 0.0245 | -0.1732 | 0/3 | insufficient_evidence:3 |
| R3 | A04 Two-Tower | 0.2368 ± 0.0233 | -0.0411 | 0/3 | insufficient_evidence:3 |
| R3 | A05 Transformer | 0.4000 ± 0.0182 | 0.1253 | 3/3 | insufficient_evidence:3 |
| FINAL | A01 Frequency / Markov | 0.2939 ± 0.0000 | — | 0/3 | supports_improvement:3 |
| FINAL | A02 LightGBM Ranking | 0.2920 ± 0.0061 | -0.0038 | 0/3 | no_gain:3 |
| FINAL | A03 Hero Embedding + Linear | 0.1142 ± 0.0210 | -0.1767 | 0/3 | no_gain:3 |
| FINAL | A04 Two-Tower | 0.2462 ± 0.0139 | -0.0474 | 0/3 | no_gain:3 |
| FINAL | A05 Transformer | 0.4361 ± 0.0100 | 0.1410 | 3/3 | supports_improvement:3 |
| BLIND | A01 Frequency / Markov | 0.2807 ± 0.0000 | — | 0/3 | supports_improvement:3 |
| BLIND | A02 LightGBM Ranking | 0.2731 ± 0.0058 | -0.0132 | 0/3 | no_gain:3 |
| BLIND | A03 Hero Embedding + Linear | 0.1087 ± 0.0247 | -0.1722 | 0/3 | no_gain:3 |
| BLIND | A04 Two-Tower | 0.2504 ± 0.0072 | -0.0356 | 0/3 | no_gain:3 |
| BLIND | A05 Transformer | 0.4292 ± 0.0024 | 0.1465 | 3/3 | supports_improvement:3 |

## 预注册判定：A02 是否稳定

- 结论：**insufficient_evidence**
- FINAL: 0/3 seeds have positive CI excluding 0
- R1: mean delta -0.0309 not positive
- R2: mean delta -0.0596 not positive
- R3: mean delta -0.0344 not positive
- BLIND: mean delta -0.0132 not positive

- A06：仍为 `pending_reproduction`（缺 prematch 归档、阵容映射、checkpoint 训练有效性证明），排行榜写 `—`。
- 英雄级语料 8 变体使用 A01 carrier，只能互相比较，不可与 A02 等算法混排。
