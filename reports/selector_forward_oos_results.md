# Selector forward OOS 复验结果（2026-11）

- 协议：`docs/selector_forward_oos_protocol.md`（先于结果写定）
- test：8 个大场 / 44 局 / 880 个决策，由 `bo7_blind_states_oos.json` 逐 step 状态重建；动作标签逐决策校验通过。
- 冻结 cache：`runs/selector_v25_cache_fullhist.pt`（train/val）；11 月 base logits 用同一组冻结策略逐行重算。
- seeds：[42, 43]（概率集成，另附 hit-mean 参考）；唯一变量 = 训练窗口起点。
- ban 阶段：本次未运行（时间成本；按协议 §4.5 为可选项，不参与主判定）。

## pick 阶段

| 臂 | 训练窗口 | n_train | Top-1 | Top-3 |
|---|---|---:|---:|---:|
| M1 | 2026-07-01..2026-08-01 | 2800 | 0.1386 | 0.2909 |
| FULL | 2024-10-01..2026-08-01 | 30510 | 0.1364 | 0.2841 |

- 主对比 M1−FULL Top-3：Δ=+0.0068，95% CI=[-0.0136, +0.0295]（决策级配对 bootstrap）。
- **判定：未复验正向增益**。

## 边界

- 单评委（selector）/ 单月（2026-11）/ 8 个大场；配对 bootstrap 为决策级，未做 series 聚类，CI 可能偏窄。
- 11 月比赛行由动作前状态重建（末步 pick 已并入）；胜负为占位值；11 月 meta 先验可能因 daily 不覆盖而为 0（两臂一致）。
