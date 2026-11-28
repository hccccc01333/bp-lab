# 预注册：S7 PROMISING 大样本复验（结果前写定，轮 3）

> S7（600 决策/2 seed）：`team_conditional_recent` vs `recent_window_prior`
> ΔTop-3 = +0.86pp CI [+0.0000,+0.0191]，ΔNLL = −0.0142 CI [−0.0272,−0.0036]。
> 按 `docs/prereg_conditions_s7.md` H-S7b 规则标记 PROMISING，必须复验。

## 1. 设置

- split=test，**全量 3,300 决策**，seeds=42/43/44/45（4 seed，共 13,200 行）；
- 算法：`uniform_legal`, `meta_prior`, `recent_window_prior`, `team_conditional_recent`；
- n-boot=5000，按系列赛聚类；输出 `reports/bench_s7_confirm/`。

## 2. 假设与判据

**H1**：`team_conditional_recent` 的 Top-3 显著高于 `recent_window_prior`
（Δ CI 下界 > 0）。
**H2**：其 NLL 显著低于 `recent_window_prior`（Δ CI 上界 < 0）。
**H3**：两指标在 4 个 seed 上方向一致。

只有 H1+H2+H3 同时成立才可称"窗口先验被超越"；
若只有 NLL 显著而 Top-3 不显著，记为"概率改善但排序未证实"；
若均不显著，S7 的 600 决策结果判为小样本假阳性并关闭该线。

## 3. 边界

- 仍是代理模仿/条件频率，不是胜率；队伍 ID 来自日志，部署需先识别对手；
- 单一联赛、forward 空。
