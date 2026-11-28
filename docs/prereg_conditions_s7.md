# 预注册：S7 — DRON 正信号归因（队伍条件 vs 潜在聚类，结果前写定，轮 3）

> `reports/bench_p3/CONCLUSION.md`：DRON-lite 显著优于静态 meta（Top-3 +3.14pp、NLL −0.386），
> 但项目既有证据说"对手类型不可辨识"。本轴直接检验增益是否来自**队伍身份条件频率**，
> 而非潜在类型聚类。

## 1. 算法

- `team_conditional_prior`：按（队伍、side、phase）统计历史 pick/ban 频率，
  平滑到静态 meta；不使用任何聚类。
- `team_conditional_recent`：同上但只统计近 60 天，平滑到 `recent_window_prior`。

训练数据严格 `< min(train_cutoff, as_of−2d)`。`surrogate=True`，caveats 说明是条件频率、
不是部署 selector、不是胜率。

## 2. 设置与判据

- test / sample=300 / seeds=42,43 / n-boot=5000；
- 对照：`meta_prior`, `recent_window_prior`, `dron_opponent_embed`；
- 输出 `reports/bench_conditions_s7/`。

**H-S7a**：`team_conditional_prior` 相对 meta 的 ΔTop-3 与 ΔNLL 不劣于 DRON 相对 meta 的
增益（即差值 CI 下界 > 0 才算"聚类多余"，若 CI 跨 0 记"无法区分"）。
**H-S7b**：`team_conditional_recent` 不优于 `recent_window_prior`（ΔTop-3 CI 上界 ≤ 0）。
若反而显著更优 → PROMISING，进入大样本复验。
**H-S7c**：队伍映射覆盖率 ≥95%，非法率 0，时间 <50ms/决策。

## 3. 边界

- 队伍 ID 直接来自日志，真实部署时需先识别对手，成本未计入；
- 一致率非胜率；单一联赛、600 决策。
