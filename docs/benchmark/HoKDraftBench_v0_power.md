# HoKDraftBench v0 — Power / MDE (internal)
# HoKDraftBench v0 — 功效与最小可检测效应(内部)

> 状态 / Status: 仪器自检,不是科学结论。数值单位均为 Top-3 行为保真度比例。
> 生成时间 / Generated: 2026-11-28T11:17:54.318871+00:00。

## 口径 / Method

- α=0.05(双侧对应 97.5% 单侧 CI 下界), β=0.2(80% 功效)。
- 经验 MDE:在小节簇差上加 δ 后重采样 2000 次,CI 下界 > 0 的比例 ≥ 80% 的最小 δ。
- 解析 MDE:(z_{1-α/2}+z_{1-β})·SD_cluster/√n_clusters。

## 结果 / Results

| arm (vs uniform) | clusters | SD(cluster diff) | observed Δ | MDE analytic | MDE empirical |
|---|---:|---:|---:|---:|---:|
| `meta_prior` | 37 | 0.0552 | 0.1597 | 0.0254 | 0.0200 |
| `recent_window_prior` | 37 | 0.0926 | 0.3183 | 0.0426 | 0.0350 |
| `coach_imitation_surrogate` | 37 | 0.0635 | 0.1866 | 0.0292 | 0.0250 |

## 读法 / Interpretation

- 观测 Δ 大于 MDE 的路径才算“本 benchmark 能分辨”;小于 MDE 的差异不得写成实质结论。
- MDE 以簇为单位计算,与逐决策独立 bootstrap 相比更保守,符合协议 §5.5 的聚类纪律。
- 样本数小的任务(如 T10 单窗口)簇数更少,MDE 会更大;跨 fold 汇总时不得用单 fold MDE 外推。

协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。
