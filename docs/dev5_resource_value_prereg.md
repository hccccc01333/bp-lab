# dev5 预注册：跨局资源价值的高功效复核

> 写于 2026-11-19，**在任何 dev5 结果产生之前**。本文件锁定主指标、判据、
> 停止规则与多重比较口径；结果出来后不得临场放宽。
>
> 前序：`reports/dev1_summary.md`（泄漏撤回，β≈+0.003～+0.006，只能排除 ≥3pp）、
> `reports/dev4_summary.md`（MDE≈3pp，需 ~4× 系列才能测 1.5pp）。
> **本轮不是复核 +0.0308（已撤回），而是把分辨率做下去。**

## 1. 研究问题

在 BO 系列的全局 BP（fearless draft）规则下，**为后续局保留高强度英雄**
是否提高当前局的获胜概率？

估计量：每 1 SD 的「未用池强度差」对应的胜率变化 β（线性概率，系列 FE）。

## 2. 数据与强度口径（无泄漏）

- 数据：`data/processed/games.parquet` 全部 2,571 个系列 / 9,857 局；
  单位 `game_index ≥ 2`（首局无跨局已用池，无变异）。
- **英雄强度完全由本地 KPL 归档自身的历史构造**，不再依赖 91m 快照：
  - `presence`（**主指标**）：系列赛日 D 之前 90 天内 `picks+bans` 计数的
    z 分（跨英雄）；严格 `date < D`，**排除同日与同系列**。
  - `winrate`（次指标）：同一窗口的英雄局胜率， shrinkage `k=20` 局向 0.5，
    严格 `date < D`。
- 强度按系列 as-of 取值；同一系列所有局共用同一强度矩阵。
- Fearless 已用池按系列内逐局 replay（`picks_blue/red`），**在决策后更新**。

## 3. 估计量与对照

- 模型：`y_it = a_series + β·d_it + γ·x_it + ε_it`
  - `d` = 队1 未用池强度和 − 队2 未用池强度和（z-scored）
  - `x` = `elo_diff/100`、`blue_is_team1`、`game_index`、`series_score1_before − series_score2_before`、`prev_game_win1`
- `a_series`：系列固定效应（within-demeaning）。
- 主规格：series FE；稳健性规格：系列×队 FE（结果只作稳健性，不参与判定）。
- SE：系列 cluster-robust sandwich + **系列 bootstrap 2,000 次**（重抽整条系列）；
  p 值用 wild cluster bootstrap（整条系列同号翻转，500 次）。
- 安慰剂：
  - A 跨英雄置换强度值（全系列同一置换）；
  - B 用同等大小的随机未用集合替换真实未用集合。
  - 每个 300 次，双侧 p = `mean(|β_placebo| ≥ |β_real|)`。

## 4. 判定规则（结果前锁定）

**多重比较**：主指标 `presence` + 次指标 `winrate` 共 2 个检验，
Bonferroni α = 0.025 → 每个指标用 **97.5% bootstrap CI**。

先做功效审计（dev4 式 wild cluster 注入，δ 网格 0～0.04，300 次），
报告本设计的 MDE（80% power）与假阳性率。

然后按以下**互斥**规则判定（先看主指标 `presence`）：

1. **阳性**：97.5% CI 下界 > 0，且点估计 > 0，且两个安慰剂 p < 0.05，
   且按系列日期前后两半各自点估计同号。
   → 报告 β 与 95% CI；进入后续复核（不立即写 reward）。
2. **确定性负结果**：CI 包含 0，但 **CI 上界 < 0.015**。
   → 结论：可排除 ≥1.5pp/SD 的效应；现有样本下没有可测资源价值。
3. **仍未分辨**：CI 包含 0 且上界 ≥ 0.015。
   → 只允许做**一次**预先声明的方差缩减复核（加入系列×队 FE + 更多赛前控制），
   用同一判据再判；若仍未分辨，**最终结论写"以本设计分辨率 X pp 为界"**，
   不得写成"证明零效应"，也不得继续试口径找正结果。

次指标 `winrate` 只作方向一致性检查：若与主指标符号相反或 CI 更宽，
不推翻主判定，但必须在报告中明示。

## 5. 停止规则

- 只运行一次主规格 + 一次（条件触发的）方差缩减规格；不因点估计大小追加口径。
- bootstrap 次数固定 2,000，不因 CI 跨零而加次数。
- 安慰剂固定 300 次，不重跑。
- 结果无论正负都写 `reports/dev5_resource_value.md` 与 JSON，并更新
  `reports/experiment_results.md`；阳性不写"胜率提升"，只写"像不像教练动作"尺子下的估计。

## 6. 复现命令（实现后填入）

```bash
python -I scripts/dev5_resource_value_power.py --audit
python -I scripts/dev5_resource_value_power.py --run
```
