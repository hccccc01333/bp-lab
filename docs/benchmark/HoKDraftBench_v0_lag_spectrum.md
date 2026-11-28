# HoKDraftBench v0 — Snapshot Lag Spectrum (internal)
# HoKDraftBench v0 — 快照 lag 连续谱(内部)

> 状态 / Status: 仪器自检。lag<2 为**无效对照臂**(当日赛果回写),仅用于定位泄漏信号。
> 生成时间 / Generated: 2026-11-28T11:33:30.193772+00:00。

## 口径 / Scope

- 同一批决策,T01 ban / T02 pick 各 400 个;91m meta prior 按 lag 0/1/2/3/7 天取快照。
- 协议 §5.3 规定 lag ≥ 2;lag=0/1 仅作泄漏对照,不得进入榜单。

## 结果 / Results

| phase | lag | Top-1 | Top-3 | NLL | valid? |
|---|---:|---:|---:|---:|---|
| ban | 0 | 0.1737 | 0.3005 | 4.0856 | no (leak) |
| ban | 1 | 0.1737 | 0.2958 | 4.0885 | no (leak) |
| ban | 2 | 0.1737 | 0.2911 | 4.0904 | yes |
| ban | 3 | 0.1737 | 0.2864 | 4.0920 | yes |
| ban | 7 | 0.1690 | 0.2676 | 4.0973 | yes |
| pick | 0 | 0.0535 | 0.1230 | 4.2766 | no (leak) |
| pick | 1 | 0.0535 | 0.1230 | 4.2781 | no (leak) |
| pick | 2 | 0.0535 | 0.1230 | 4.2792 | yes |
| pick | 3 | 0.0535 | 0.1230 | 4.2814 | yes |
| pick | 7 | 0.0428 | 0.1176 | 4.2836 | yes |

## 边界 / Boundaries

- 与胜率口径 lag=0 AUC 0.808 → lag≥2 0.497 的落差不同源:
  本脚本是 imitiation 保真度,泄漏幅度取决于下游任务,不得互相换算。
- lag 谱的“拐点”只说明快照日与决策日的相关结构,不是模型性能提升。

协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。
