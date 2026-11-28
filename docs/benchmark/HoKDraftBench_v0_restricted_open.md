# HoKDraftBench v0 — Restricted / Open Instrument Check (internal)
# HoKDraftBench v0 — 受限层与开放问题仪器自检(内部)

> 状态 / Status: **非计分**。T06 标签只在评估服务器内可见;T07/T08/T09 维持非计分开放问题。
> 生成时间 / Generated: 2026-11-28T11:17:54.598014+00:00。

## T06 教练风格识别(受限)

| 诊断量 | 值 | 来源(仓库相对路径) |
|---|---:|---|
| 教练内前后半段英雄池 JS² | 0.1069 | `reports/coach_moe_real.md` |
| 教练间英雄池 JS² | 0.0875 | `reports/coach_moe_real.md` |
| 等样本熵信噪比 | 1.0 | `reports/coach_moe_real.md` |
| 全局基线样本外胜负 AUC | 0.5965 | `reports/coach_moe_real.md` |
| + 教练固定效应样本外胜负 AUC | 0.5797 | `reports/coach_moe_real.md` |
| 教练蒸馏跨时间相关 | 0.236 | `reports/coach_moe_real.md` |
| 教练 LOTO 正结果折数 | 0 | `reports/coach_moe_real.md` |
| 教练 LOTO 折数 | 25 | `reports/coach_moe_real.md` |

服务器接口演示:60 决策,聚合准确率 0.0000,
per-label feedback = None,标签来源 = `server-memory only (synthetic demo)`。

**表述上限**:公开 BP 行为中没有稳定教练指纹;不得表述为“教练风格可提升胜率”。
标签来自外部人工整理(`coach_tenures.csv`,confidence=medium),不下发公开包。

## T07/T08/T09 开放问题(非计分)

| 任务 | 结论 | 证据(仓库相对路径) |
|---|---|---|
| T07 阵容价值 | AUC≈0.51–0.61;价值可信度闸门 NO-GO | `reports/outcome_full_metrics.json`, `docs/value_credibility_protocol.md`, `dapan_bp/reports/D1_negative.md` |
| T08 未见组合 | 固定全池 recall@5=0,CI [0, 0.33];时间留出一崩到底 | `docs/invention_pilot.md`, `docs/peak_combo_value.md` |
| T09 资源分配 | β=+0.0064 [−0.0063,+0.0186];可排除 ≥1.86pp/SD 效应 | `reports/dev5_resource_value.md`, `docs/dev5_resource_value_prereg.md` |

## 升级条件 / Promotion gate

- 三个开放问题只有在出现**独立可信标签**并通过新预注册后才允许升级为计分任务;
  当前证据均为负结果或 NO-GO,不因换口径重启。
- T06 若未来开放服务端提交,必须保持:容器提交、隐藏标签、只返回聚合指标与 CI、查询日志。

协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。
