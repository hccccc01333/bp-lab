# 预注册：S11 — 44 局双标签审计（重建顺序 vs 真实 bp_list，结果前写定，轮 6）

> 历史 benchmark 用 `build_sequence(5)` 把最终英雄集合拆成 20 手；2026-11 归档同时提供
> 真实逐手 `bp_list`。这 44 局构成天然对照，可直接检验"重建标签是否有系统偏差"，
> 以及这种差异是否会改变算法排名。用户已确认 BP 顺序无误，本轴把该判断变成可复现证据。

## 1. 数据

- 真实标签：`games_nov_2026.parquet`（从 `bp_list` 按 camp/action 顺序导出）；
- 重建标签：同一 44 局的**英雄集合**（按英雄 id 排序，模拟只存集合的归档），
  再由 TaskBuilder 用 `build_sequence(5)` 模板拆成 20 手 → `games_nov_reconstructed.parquet`；
- 两版只差"每 (phase, side) 队列内部的顺序"，其余字段完全相同。

## 2. 判据

**H1（序列一致性）**：44 局中真实 `bp_list` 的 (phase, side, hero) 序列与
`build_sequence(5)` 模板逐手一致的比例。若 < 100%，逐局列出差异位置与类型。
**H2（指标影响）**：同一批算法在两套标签上的 Top-3/NLL 差异。
算法：`uniform_legal`, `meta_prior`, `recent_window_prior`, `masked_bc`,
`dron_opponent_embed`, `seq_opponent_gru`。samples=all, seeds=42/43, n-boot=5000。
**H3（排名稳定性）**：两套标签下算法排序是否一致（以 paired CI 判定，不做事后调参）。

## 3. 边界

- 只覆盖 2026-11 的 44 局；历史其他赛季只有重建标签，不能外推 100% 一致；
- 两版都是与教练动作的一致率，不是胜率。

输出：`reports/bench_label_audit/`。
