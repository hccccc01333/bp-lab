# 预注册：条件 S1 — BO3/BO5/BO7 赛制分层（结果前写定，轮 2）

## 1. 样本事实（先查后写，非结果）

- 训练期（<2026-09-01）：BO3 473 局、BO5 7,340 局、BO7 1,819 局；
- test（2026-10）：BO5 144 局、BO7 21 局、**BO3 0 局**；
- 因此 BO3 只能用 train 切分做**样本内描述**，不得当作泛化结论。

## 2. 设置

- 每个水平 sample=300 / seed=42 / n-boot=1000；
- 算法：`uniform_legal`, `meta_prior`, `recent_window_prior`, `coach_imitation_surrogate`；
- 水平：test+BO5、test+BO7、train+BO3（明确标注 in-sample）；
- 输出 `reports/bench_conditions_s1/`。

## 3. 假设

**H-S1a**：`recent_window_prior` 相对 `meta_prior` 的优势（ΔNLL、ΔTop-3）在 BO5 与 BO7
下方向一致且 CI 不跨 0。
**H-S1b**：BO7 的优势幅度 ≥ BO5（更多局数 → 全局 BP 池更深 → 约束信息更多）。
- BO7 仅 21 局，若 CI 重叠则记"无分辨率"，不宣称赛制效应。
**H-S1c**：BO3 训练期的结论只作描述：报告窗口先验是否仍领先，
但标注 in-sample 与版本混杂，不进入部署判定。

## 4. 边界

- 每水平 300 决策 / 单 seed；BO7 样本少；
- 指标仍是与教练动作一致率。
