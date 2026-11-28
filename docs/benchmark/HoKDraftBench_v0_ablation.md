# HoKDraftBench v0 — Leakage / As-of Ablation (internal)
# HoKDraftBench v0 — 泄漏与 as-of 消融(内部)

> 状态 / Status: 仪器自检,**不是计分任务**。`global_rate` 与 `snapshot_lag0` 是故意构造的泄漏臂,
> 仅用于量化泄漏幅度,不得进入任何榜单或当作有效基线。
> 生成时间 / Generated: 2026-11-28T10:48:51.287449+00:00。

## 口径 / Scope

- 同一批测试决策(T01 ban / T02 pick),四臂共享合法候选池与教练动作标签。
- `snapshot_lag2` 为协议 §5.3 合规臂(lag ≥ 2 天);其余臂只做泄漏对照。
- `global_rate` 在全量 9,857 局上先统计再切分,违反协议 §6“全局统计穿越”禁令。

## 结果 / Results

| phase | arm | Top-1 | Top-3 | NLL | valid? |
|---|---|---:|---:|---:|---|
| ban | `uniform_legal` | 0.0000 | 0.0610 | 4.7680 | yes |
| ban | `global_rate` | 0.1127 | 0.2300 | 4.7540 | no (leak) |
| ban | `snapshot_lag0` | 0.1737 | 0.3005 | 4.0856 | no (leak) |
| ban | `snapshot_lag2` | 0.1737 | 0.2911 | 4.0904 | yes |
| pick | `uniform_legal` | 0.0053 | 0.0856 | 4.7408 | yes |
| pick | `global_rate` | 0.0588 | 0.1070 | 4.7358 | no (leak) |
| pick | `snapshot_lag0` | 0.0535 | 0.1230 | 4.2766 | no (leak) |
| pick | `snapshot_lag2` | 0.0535 | 0.1230 | 4.2792 | yes |

配对聚类 bootstrap(泄漏臂 − 合规臂,按 series 聚类,5000 次):

| phase | arm | ΔTop-3 [95% CI] | ΔNLL [95% CI] |
|---|---|---|---|
| ban | `global_rate` | -0.0374 [-0.0883, 0.0177] | 0.6241 [0.5122, 0.7291] |
| ban | `snapshot_lag0` | 0.0115 [0.0000, 0.0319] | -0.0064 [-0.0113, -0.0013] |
| pick | `global_rate` | -0.0035 [-0.0807, 0.0748] | 0.4646 [0.3973, 0.5322] |
| pick | `snapshot_lag0` | 0.0000 [0.0000, 0.0000] | 0.0011 [-0.0059, 0.0097] |

## 边界 / Boundaries

- 全部数字为行为保真度;泄漏臂的“提升”不是模型进步,而是口径污染的观测。
- 本轮模仿口径下,`snapshot_lag0` 的 ban ΔTop-3 = +0.0115,CI 下界 0.0000(边缘),pick 完全一致;
  `global_rate` 的 NLL 反而更差(ΔNLL > 0.46),说明全量频率在 imitiation 口径下是过期先验,
  不是有效泄漏收益。这与仓库胜率标签消融(lag=0 AUC 0.808 → lag≥2 后 0.497,见 `reports/leak_audit.md`)
  **方向不同但同源**:标签泄漏幅度取决于下游任务,不得把胜率口径的 0.31 AUC 落差套到 imitiation 分数上。

协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。
