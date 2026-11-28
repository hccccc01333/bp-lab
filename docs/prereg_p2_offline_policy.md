# 预注册：P2 离线 RL / 策略优化批次（结果前写定，2026-11-20 轮 2）

> 承接 `reports/bench_p1/CONCLUSION.md`：窗口先验仍最强，ROSMO/Gumbel 仅在相对静态 meta 上有信号。
> 本批检验"能否从离线数据学出更好的决策策略"，而不是再调频率表。
> 开跑后不得改判据。

---

## 1. 算法（受控分组）

**离线价值/策略族**（`docs/survey_2021_2026/05_value_offline.md`）：
- `discrete_iql`：期望回归 + 优势加权行为克隆；
- `discrete_cql`：保守 Q 学习（CQL 正则），与 IQL 共用网络/数据；
- `td3_bc_discrete`：TD3+BC 的离散动作版（Q 梯度 + BC 正则）。

**在线/策略梯度族**（`docs/survey_2021_2026/03_policy_rl.md`）：
- `masked_ppo`：动作掩码 PPO（小规模 CPU 训练步数）；
- `masked_ppo_bc_warm`：同一 PPO，但用行为克隆初始化策略。

**受控对照**：`masked_bc`（P1 已注册）是所有这些方法的监督学习锚点；
`recent_window_prior` 是全局最强基线；`meta_prior` 是静态锚点。

---

## 2. 数据与切分

- split = test（2026-10），sample = 300/seed，seeds = 42/43；
- 训练数据只能来自 `< 2026-09-01` 且 `<= as_of − 2 天` 的离线对局；
- 91m 快照滞后 ≥2 天；离线标签由最终阵容按 `build_sequence` 重建（不可辨识 intra-block 顺序）；
- CPU-only，每个算法训练 ≤3 分钟，推理 ≤20ms/决策（超预算记 FAIL）。

---

## 3. 假设与判据

**H1（离线 RL vs BC）**：`discrete_iql` 的 Top-3 高于 `masked_bc`
（配对聚类 bootstrap 95% CI 下界 > 0）。
- 次级：`discrete_cql` / `td3_bc_discrete` 分别报告相对 BC 的 ΔNLL；不做多重比较校正，
  但三条线逐条给出 CI，不挑最优者宣称胜利。

**H2（PPO vs BC）**：`masked_ppo_bc_warm` 的 Top-3 高于 `masked_bc`。
- 预期方向不确定：CSR 文献中 DRL 未超 BC 与 PPO，本项目也可能复现负结果；
- 若 PPO 未超过 BC，按 kill criteria 关闭"在线策略优化"线。

**H3（全局最强）**：本批所有算法的 Top-3 与 NLL 均不优于 `recent_window_prior`。
- 若某算法双指标显著超过它 → 标记 PROMISING，进入全量 4 seed 复验；
- 否则这些路线的结论限定为"在当前代理输入/离线标签下无 deployable 增益"。

**H4（机制完整性）**：非法动作 = 0；legal-mass 误差 < 1e-8；训练/推理时间达标；
三个 seed 稳定性（42/43）方向一致。任何一项失败 → 该算法 FAIL。

---

## 4. 边界声明（不可跨过）

- Top-k 是与教练动作的一致率；离线标签是重建的，不是人工时间戳；
- 无可信价值模型、无可信 OPE（轨迹 IPS ESS 1–2/165），**不得宣称胜率提升**；
- 离线 RL 的 reward 只能是透明代理（proxy_game_win / 教练动作似然），
  必须在算法 caveats 中写明；代理上的 Q 优势不等于真实决策质量。

---

## 5. 输出

```
reports/bench_p2/<timestamp>/*.json|csv
reports/bench_p2/paired.json
reports/bench_p2/CONCLUSION.md  # H1–H4 逐条 PASS / FAIL / 无证据
```
