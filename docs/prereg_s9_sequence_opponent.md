# 预注册：S9 — 序列对手模型 vs 浅层对手嵌入（结果前写定，轮 5）

> P3/forward 已证明 DRON-lite（队伍共现 PCA+kmeans + 条件频率）显著优于静态 meta。
> 但它是浅层聚合，没有使用 BP 的**序列结构**。本轴检验用序列模型直接预测下一手是否带来增益。

## 1. 算法

新算法 `seq_opponent_gru`（新文件 `src/kplbp/bench/algo_sequence_opponent.py`）：
- 输入：当前局已发生的 (phase, side, hero_id) token 序列 + 已用池；
- 小型 GRU（emb 32 / hidden 64 / 1 层）预测**对手**下一手 hero 分布；
- 训练标签来自历史 ≤ train_cutoff 的逐手序列（历史顺序经项目模板确认），
  只在 as_of−2d 之前取样；CPU，确定性，<50ms/决策推理；
- `surrogate=True`，caveats 明确"序列监督、代理目标、非部署 selector、非胜率"。

## 2. 设置与判据

- 评测：2026-11 forward 真实逐手 880 决策 / 4 seed（与 `reports/bench_forward/` 同一协议）；
- 对照：`meta_prior`, `recent_window_prior`, `dron_opponent_embed`；
- n-boot=5000，按系列赛聚类；输出 `reports/bench_seq_opponent/`。

**H1**：`seq_opponent_gru` vs `meta_prior` ΔTop-3 CI 下界 > 0。
**H2（非劣）**：`seq_opponent_gru` vs `dron_opponent_embed` 的 ΔTop-3 CI 下界 > −2pp
（允许最多 2pp 的差距，换取序列结构的完整性）。
**H3**：任何算法相对 `recent_window_prior` 的 ΔTop-3 CI 上界 ≤ 0（冠军不被超越）。
**H4**：序列模型 NLL 不显著差于 DRON（ΔNLL CI 上界 < +0.2）。

## 3. 边界

- 训练用重建顺序、评测用真实顺序，存在分布差异，必须如实报告；
- 单赛事 44 局 forward；不是胜率；不触发任何"决策质量"宣称。
