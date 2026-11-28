# HoKDraftBench v0 — T03 with Learned Surrogates (internal)
# HoKDraftBench v0 — T03 学习类替身(内部)

> 状态 / Status: 内部机制对照,**不是公开排行榜**。所有数值均为行为保真度。
> 生成时间 / Generated: 2026-11-28T11:17:42.790856+00:00; harness `kplbp-bench/0.1.0`。

## 口径 / Scope

- `--max-games 30` 保留完整 20 手对局;seeds [42, 43];
  5000 次按 series 聚类 bootstrap。
- `masked_bc` / `listnet_hero_id` / `behavior_transformer` 是研究替身,**不是部署 selector**;
  部署 v29np 维持 `pending_reproduction`。
- 与透明基线共用同一 free-running rollout 与序列级指标。

## 结果 / Results

| algorithm | Top-1 | Top-3 | NLL | full-match | prefix len | illegal acts | surrogate |
|---|---:|---:|---:|---:|---:|---:|---|
| `uniform_legal` | 0.0090 | 0.0238 | 4.7484 | 0.0000 | 0.0000 | 0 | no |
| `meta_prior` | 0.0287 | 0.0967 | 4.6692 | 0.0000 | 0.0656 | 0 | no |
| `recent_window_prior` | 0.0779 | 0.1836 | 3.9357 | 0.0000 | 0.1557 | 0 | no |
| `coach_imitation_surrogate` | 0.0549 | 0.1176 | 4.5091 | 0.0000 | 0.1475 | 0 | yes |
| `masked_bc` | 0.0230 | 0.0635 | 4.5861 | 0.0000 | 0.0984 | 0 | no |
| `listnet_hero_id` | 0.0309 | 0.0811 | 4.7438 | 0.0000 | 0.0656 | 0 | no |
| `behavior_transformer` | 0.0273 | 0.0734 | 4.7433 | 0.0000 | 0.0656 | 0 | no |

## 边界 / Boundaries

- 学习类替身在本样本上是否超过简单 `recent_window_prior` 是诚实观测,不得包装为正结果。
- T03 序列完全匹配率若为 0,是所有臂的共同负结果,不因加入学习模型而改变。
- 逐手顺序来自 `build_sequence` 模板重建(`order_source=reconstructed_from_sets`);
  真值在外部 `bp_list`,发布状态 `TBD / 需确认`。

协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md);
核心基线: [深度报告](HoKDraftBench_v0_deep.md)。
