# Research Lab V4 — 最终结果（as-of 全量语料）

> 全部 75 份归档完成（5 起点 × 5 方法 × 3 种子）。协议与预注册判定写死于
> [V4 文档](RESEARCH_LAB_V4.md)；机器可读汇总见
> [summary.json](../reports/research_lab_v4_summary.json) /
> [summary.md](../reports/research_lab_v4_summary.md)。

## 1. 结论

### A02：彻底出局

把 as-of meta 率的来源从回溯清洗语料改为当时的全量公开比赛后，
A02 在**每一个起点都输给 A01**：

| 起点 | A02 vs A01 (Top-3 Δ) | 判定 |
| --- | ---: | --- |
| R1 | −3.09pp | no_gain |
| R2 | −5.96pp | no_gain |
| R3 | −3.44pp | insufficient_evidence（7 聚类） |
| FINAL | −0.38pp | no_gain |
| 2026-11 盲测 | −1.32pp | no_gain |

预注册判定：**`insufficient_evidence`**（实际上是稳定的负向）。
V2 的 +25.6pp、V3 的 +4–7pp 都是在特定 meta 率构造下才成立的假象：
A02 的优势对"as-of 特征从哪种语料统计"高度敏感，不构成可泛化的算法优势。
这一条与最初的担心（数据清洗口径决定结论）直接呼应。

### A05：跨协议稳健领先者

| 起点 | A05 vs A01 (Top-3 Δ) | 正且 CI 排除 0 的种子 |
| --- | ---: | :---: |
| R1 | +12.40pp | 3/3 |
| R2 | +12.23pp | 3/3 |
| R3 | +12.53pp | 3/3（起点整体降级） |
| FINAL | +14.10pp | 3/3 |
| 2026-11 盲测 | +14.65pp | 3/3 |

按预注册规则（V4 盲测仍为正且 3/3 CI 排除 0），A05 升级为
**跨协议稳健领先者**。它在 V1/V2/V3/V4 归档中均保持正向；但 A05 不消费
meta pick/ban rates，V2→V3→V4 更换 meta 率来源对 A05 并非真正的特征干预
（见 §3），不能把这种一致性当成“A05 对 meta 率来源敏感/不敏感”的实证。

## 2. V4 盲测榜（2026-11，唯一一次保留语料评估）

| 模型 | Top-3 均值 ± sd | Δ vs A01 | 判定 |
| --- | ---: | ---: | --- |
| A05 Transformer | 0.4292 ± 0.0024 | +14.65pp | supports_improvement（3/3） |
| A01 Frequency / Markov | 0.2807 ± 0.0000 | — | 基线 |
| A02 LightGBM | 0.2731 ± 0.0058 | −1.32pp | no_gain |
| A04 Two-Tower | 0.2504 ± 0.0072 | −3.56pp | no_gain |
| A03 Hero Embedding + Linear | 0.1087 ± 0.0247 | −17.22pp | no_gain |
| A06 v29np | — | — | pending_reproduction |

## 3. 与 V3 的差异解读

- **A05 的 meta 协议是结构性恒等，不是“几乎不变”**：A05 只消费动作前缀、
  `draft_context`（side/phase/game/used-count 等全局标量与静态 role 特征）和
  legal mask，不读取 `HeroTable.meta_pick_rate/meta_ban_rate`；因此把
  `meta_rate_mode` 从 V3 `lagged` 改为 V4 `asof_full` 对 A05 是 **no-op**。
  归档复核也一致：5 起点 × 3 种子的 15 组 A05 `predictions.parquet`，
  除 `latency_ms` 外，`decision_id/series_id/phase/expert_index/candidate_ids/
  scores/ranking/candidate_policy/score_kind` **逐元素完全一致**；FINAL Top-3
  0.4361→0.4361 是结构事实，不是 meta 敏感性证据。
- A01 FINAL 0.2933→0.2939、A03 FINAL 0.1142→0.1142；A01 确实使用 meta 先验，
  A03 与 A05 一样不读取 meta rates。不能把三者合并解释为同一种“对 meta 不敏感”。
- A02 变化最大（FINAL 0.3441→0.2920，盲测 0.2330→0.2731）：
  它在 V3 看似的优势完全来自清洗语料的 as-of 率；换成真实可观测率后消失。
- A04 也小幅变化（FINAL 0.2478→0.2462），仍 `no_gain`。

**方法论结论**：任何"模型胜出"的声明都必须同时报告特征口径敏感性。
单看一个协议的数字，可能得出完全相反的结论——这正是 V1→V2→V3→V4
四次修正连续改写 A02 判定的原因。

## 4. 角色特征核查（为什么 V4 不再改 role）

- `hero_role_patch.json`（30 个 unknown→分路补丁）没有日期字段；
- `heroes.parquet` 与 `heroes_before_role_patch.parquet` 逐列完全一致，
  30 个英雄在两份文件里都是 `unknown`，补丁从未落到当前英雄表；
- 因此 `role_onehot` 不携带"补丁后的未来信息"，没有可按日期回退的泄漏。
  `validity_audit.role_annotation_asof=False` 只表示"非 as-of 构造"，
  不是发现了泄漏。

## 5. 局限与下一步

1. A05 虽跨协议稳健，但只在 2026-11 一个前向窗口盲测过；
   后续 2026-12+ 前向数据到位后应继续验证。
2. 只用了 3 个种子；跨起点一致性提高了置信度，但不能替代更多随机种子。
3. A06 仍缺三样素材（见 [A06 素材请求](A06_ASSET_REQUEST.md)），
   排行榜继续写 `—`。
4. V1/V2/V3/V4 四套归档并存，任何结论都应注明来自哪套协议。
5. **clean-commit provenance unresolved**：V4 的 15 份主实验 `metrics.json` 都记录
   `git_commit=a3a24a9dca6e`，V3 主实验按起点分别记录
   `73991b9a91e2 / 4ffa9f18254e / e45d3743becf / 13df038fdc86`；但归档没有
   运行工作区是否 clean 的标志，也没有完整代码/数据快照 hash。commit 字段本身
   不能证明“除 meta 协议外代码与数据完全一致”，故 clean-commit provenance 仍未解决。
   A05 的结构恒等由特征依赖与逐决策预测一致性证明，不依赖该未决 provenance。
