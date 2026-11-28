# 预注册：条件 S5 — 削减训练样本（结果前写定，2026-11-20 轮 2）

> 研究要求"有时候把条件削减去做研究"。本轴用 `--train-fraction` 只缩小算法可见的
> 训练历史，**评测任务仍用完整 test 集**，因此可直接比较"少数据下谁更稳"。

---

## 1. 设置

- split = test，sample = 300，seed = 42，n-boot = 1000；
- `--train-fraction` ∈ {0.10, 0.50, 1.00}（按 seed 确定性抽样整局历史）；
- 算法：`uniform_legal`, `recent_window_prior`, `coach_imitation_surrogate`,
  `masked_bc`, `listnet_hero_id`, `behavior_transformer`, `one_step_rosmo`；
- 输出 `reports/bench_conditions_s5/`。

## 2. 假设与判据

**H-S5a（单调性）**：训练数据减少时，所有依赖历史频率/学习的算法 NLL 单调变差
（fraction 0.10 > 0.50 > 1.00，NLL 越大越差）。
- 判据：相邻水平的配对差 ΔNLL 的 95% CI 完全为正；若 CI 跨 0，记为"无分辨率"。

**H-S5b（数据瓶颈假说）**：低数据水平下，学习类算法（`masked_bc`, `listnet_hero_id`,
`behavior_transformer`）相对 `recent_window_prior` 的劣势**扩大**。
- 判据：ΔNLL(learned − window) 在 0.10 水平显著大于 1.00 水平的对应值（CI 不跨 0）。
- 若成立 → 瓶颈主要在样本量/标签质量，优先补数据而非换架构；
  若不成立 → 瓶颈在目标函数/表征，继续做 P2 离线 RL 与 PPO 对比。

**H-S5c（随机尺）**：`uniform_legal` 在所有水平上表现不变（CI 跨 0），
否则说明抽样改变了对局构成、尺子本身受污染，需要重跑。

## 3. 边界

- 单 seed / 300 决策，方向性诊断；
- 抽样的是整局历史，可能改变英雄分布与版本覆盖；
- 所有指标仍是与教练动作一致率，不是胜率。
