# 用户本地优化器原型（P0/P1/P2）接入 OOS 固定集

> 协议 [ilp_baseline_protocol.md](../docs/ilp_baseline_protocol.md) §9（结果未运行前写定）。同一 440 行 pick 集、同一 selector top-8 候选池；系数按比赛日 as-of 只用历史比赛。
> 描述性统计系数，非因果强度；P2 非完整博弈树；代理目标诊断，不改部署。

## 1. 结果

| 臂 | 模型 | Top-1 | Top-3 | ΔTop-3 vs S0 | 95% CI | 相对 S0 改动率 |
|---|---|---:|---:|---:|---|---:|
| S0 | selector v29np | 15.68% | 34.32% | +0.00pp | — | — |
| O0 | P0 线性 | 10.45% | 22.95% | -11.37pp | [-15.10, -7.71]pp | 69.8% |
| O1 | P1 + 配合 | 11.14% | 22.27% | -12.05pp | [-16.04, -8.54]pp | 69.3% |
| O2 | P2 + 克制 + 鲁棒 | 13.64% | 27.27% | -7.05pp | [-10.21, -4.37]pp | 51.4% |

- 求解状态：{'O0:infeasible': 91, 'O0:optimal': 349, 'O1:infeasible': 91, 'O1:optimal': 349, 'O2:infeasible': 174, 'O2:optimal': 266}
- 判定：**no_evidence**（§9：Δ>0 且 CI 下界>0 才算正向证据）。

## 2. 与既有结论的关系

- `docs/OPTIMIZER.md` 已记录 P1 的 LP 松弛出现分数解（上界 1.9295 vs 整数最优 1.8121），P2 时间外检验增益 −1.1pp、`generalizes=false`。
- 本实验在**同一固定集**上复核：P0/P1/P2 与 selector 共用 8 人候选池，只换系数与约束结构，因此差异可归因于「优化目标」本身。
- 结论边界：Top-3 一致率不是胜率；「未观察到增益」不等于「证明无效」。

## 3. 复现

```bash
python -I scripts/experiment_optimizer_arms.py
```