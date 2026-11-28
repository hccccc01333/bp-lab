# P3 组合优化 / 对手建模横评结论（按 `docs/prereg_p3_combinatorial_opponent.md` 判定）

> 12 算法 / 600 决策 / 2 seed / runtime 56.2s。原始 `bench_20261120T195343_df8f8f54.*`，
> 配对 `paired.json`（`scripts/analyze_bench_p3.py`）。

## 1. 总表

| 算法 | Top-3 | NLL |
|---|---:|---:|
| **`recent_window_prior`** | **0.283** | **3.573** |
| `dron_opponent_embed` | 0.158 | 4.255 |
| `meta_prior` / `blind_g7_batch`(fallback) | 0.127 | 4.618 |
| `series_dp_full` | 0.123 | 4.630 |
| `ilp_lineup` / `cpsat_lineup` | 0.122 | 5.171 |
| `bwk_primal_dual` | 0.123 | 4.699 |
| `psro_lite_br` | 0.100 | 4.580 |
| `series_dp_marginal` | 0.097 | 4.663 |
| `lazy_submodular_greedy` | 0.108 | 5.576 |

## 2. 判定

**H1（换更强求解器救 ILP）：FAIL，且是最干净的负结果之一。**
`cpsat_lineup` 与 `ilp_lineup` 在 600 决策上 Top-1/Top-3/NLL **逐决策完全相同**
（Δ=0，CI=[0,0]，符号 0/0/41）。agent 独立验证：159/159 pick 决策的 top-1 与 top-3 集合一致。
→ 求解器不是瓶颈，输入代理系数才是。**"上 OR-Tools/CP-SAT"这条工程路线在此关闭**。

**H2（对手信号）：DRON PASS，PSRO-lite FAIL。**
- `dron_opponent_embed` vs meta：ΔTop-3 = **+3.14pp**，CI [+1.80,+4.66]，符号 18/1/22；
  ΔNLL = **−0.386**，CI [−0.454,−0.313]，符号 2/39/0 → **显著优于静态 meta**。
- `psro_lite_br` vs meta：ΔTop-3 = −2.80pp，CI [−4.57,−1.25]（更差）；
  ΔNLL = −0.057，CI [−0.118,+0.008]（无分辨率）。
→ 这是本项目在静态先验之上**第一个独立可复现的正信号**：队伍级阵容共现嵌入带来了
超出全历史频率的信息。但要注意它仍显著弱于窗口先验（ΔTop-3 −12.4pp，ΔNLL +0.666），
且项目既有证据表明"对手类型"本身不可辨识（Jaccard 0.12、门控 AUC 0.53–0.58）——
因此增益更可能来自**队伍条件频率**（谁常选什么），而不是聚类出的潜在类型。
需要下一步消融：去掉聚类、只做队伍条件频率，看增益是否保留。

**H3（全局最强）：PASS。** 近期窗口先验对 P3 所有算法双指标均显著领先：
vs DRON ΔTop-3 +12.4pp / ΔNLL −0.666；vs CPSAT +15.8pp / −1.581；
vs BwK +15.8pp / −1.132；vs 全系列 DP +15.8pp / −1.061（CI 均不跨 0）。

**H4（完整性）：PASS。** 非法率 0，归一化误差 ≤4.4e-16，全部算法两 seed 同向，
最慢 CPSAT 平均 8.4ms（含 load 尖峰 p95 46.7ms），低于 50ms 典型预算。

**附加（DP 机制）**：`series_dp_full` vs `series_dp_marginal`：ΔTop-3 = +2.83pp
CI [+1.40,+4.52]；ΔNLL = −0.032 CI [−0.044,−0.019]。
→ 把全局 BP 已用池接入系列赛 DP 的递归**确实带来小的显著改进**，
但幅度远小于窗口效应；代理胜率仍是瓶颈。`blind_g7_batch` 在 test（非盲）上按设计退化为 meta，
不作为盲选结论；语料无 3-3 实战盲选记录，相关验证只能是合成的。

## 3. 工业含义

1. **不要投入更强求解器**：ILP 与 CP-SAT 输出完全相同，瓶颈是价值/系数输入。
2. **对手/队伍条件信息值得保留**：DRON-lite 是静态 meta 之上的正信号，
   可作为"窗口先验 + 队伍条件"组合的候选组件，但必须先做"去聚类"消融确认增益来源。
3. **系列 DP 的状态接入有微弱但真实的机制收益**，不足以单独部署。
4. 窗口先验仍不可撼动：所有 P3 方法都明显落后。

## 4. 边界

- DRON 是轻量机制代理（无 RNN 辅助损失、无 self-play），不是原论文复现；
  聚类标签可置换、K 未调；正信号是与教练动作的一致率，不是胜率；
- 所有 P3 算法 `surrogate=True`，代理系数/收益/价值，不作决策质量宣称；
- 600 决策 / 2 seed / 单一联赛 / forward 空。
