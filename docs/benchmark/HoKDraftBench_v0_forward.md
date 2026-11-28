# HoKDraftBench v0 — T03 on True-Order Forward Archive (internal)
# HoKDraftBench v0 — 真顺序 forward 语料上的 T03(内部)

> 状态 / Status: 内部基线,**不是公开排行榜**。所有数值均为行为保真度。
> 生成时间 / Generated: 2026-11-28T11:17:47.619887+00:00; harness `kplbp-bench/0.1.0`。

## 口径 / Scope

- 数据:`data/processed/games_with_nov.parquet` 的 2026-11 段,44 BO7 局 / 8 系列赛,纯 OOS。
- 顺序:官方 `bp_list` 真顺序(经 converter 保序写入 per-side 列表),
  `order_source=true_bp_list_forward`,**无重建伪影**。
- seeds [42, 43, 44, 45];全 20 手;5000 次按 series 聚类 bootstrap。
- 训练先验截止在 forward 窗口之前(`--split forward` 的 `train_cutoff=2026-10-01`),无未来数据。

## 结果 / Results

| algorithm | Top-1 | Top-3 | NLL | full-match | prefix len | illegal acts | expert-legal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `uniform_legal` | 0.0034 | 0.0148 | 4.7198 | 0.0000 | 0.0000 | 0 | 0.9318 |
| `meta_prior` | 0.0341 | 0.0989 | 4.6439 | 0.0000 | 0.0909 | 0 | 0.8352 |
| `recent_window_prior` | 0.0784 | 0.1830 | 3.9140 | 0.0000 | 0.2500 | 0 | 0.7591 |
| `coach_imitation_surrogate` | 0.0489 | 0.1193 | 4.4193 | 0.0000 | 0.1818 | 0 | 0.8364 |

## 与重建口径的对照 / Comparison with reconstructed order

- 核心报告(`HoKDraftBench_v0_deep.md`)的 T03 在 test=2026-10 上用 `build_sequence` 模板重建顺序,
  已记录 hero-id 排序伪影(compounding 报告第 2 手 13.89% 伪影命中)。
- 本报告的 forward 集是真顺序、BO7、不同时间窗,**绝对值不可直接相减**;
  唯一可比的结论是:完全匹配率在两种口径下都为 0,序列级任务对透明基线仍是负结果。
- 若未来官方 `bp_list` 获授权随基准发布,应以本脚本的 `true_bp_list_forward` 口径替换重建口径。

## 边界 / Boundaries

- 44 局 / 8 系列赛是小样本;按 series 聚类 bootstrap 的 CI 会很宽,不得当精确估计。
- 全部数字为行为保真度,不是胜率或决策质量;峰赛/职业 meta 相关性本就极弱(协议 §4.10)。

协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md);
核心基线: [深度报告](HoKDraftBench_v0_deep.md);
重建伪影: [复利误差](HoKDraftBench_v0_compounding.md)。
