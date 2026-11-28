# 预注册：条件 S3 — 信息集削减（结果前写定，2026-11-20 轮 2）

> 对照 P0/P1 的"完整信息"设定，把对手已选英雄隐藏，检验搜索类算法的优势是否依赖
> 观测到的状态信息。这是"削减条件"，不是换指标。

---

## 1. 设置

- split = test，sample = 100，seed = 42，n-boot = 1000；
- `--info-mode` ∈ {`full`, `opponent_picks_hidden`}；
- 算法：`recent_window_prior`（不读状态，作为不变量尺）、`pimc_determinization`,
  `gumbel_mcts_lite`, `one_step_rosmo`（后三者读取任务状态/代理价值）；
- 输出 `reports/bench_conditions_s3/`。

## 2. 假设与判据

**H-S3a（信息价值）**：`gumbel_mcts_lite` / `pimc_determinization` 在隐藏对手选择后
Top-3 下降、NLL 上升（配对 CI 不跨 0）。
- 若两指标都不变 → 说明这些算法实际没有利用状态信息，P1 中相对 meta 的增益来自代理先验而非搜索。

**H-S3b（不变量）**：`recent_window_prior` 在两个 info-mode 下完全一致（Δ=0，CI=[0,0]）。
- 若不一致，说明 harness 的状态过滤污染了频率输入，本轴判定失效并修复。

**H-S3c（相对优势）**：在 `opponent_picks_hidden` 下，搜索算法相对窗口先验的劣势
不缩小（即信息受限时它们不会反超）。
- 若某搜索算法在隐藏信息下反超窗口先验 → PROMISING，进入全量复验。

## 3. 边界

- 100 决策 / 单 seed / 41 系列赛，只作方向性诊断；
- proxy value 不可信，搜索类结果仍为机制检验，不作胜率宣称；
- `blind`（G7 全盲）单独记为备注，不与 `opponent_picks_hidden` 混为一谈。
