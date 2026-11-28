# dev6 预注册：对手下一手意图是否可预测（2026-11-19）

> 在任何 dev6 结果产生之前写好。判据不得事后放宽。
>
> 前序：`docs/agent_intent.md` 把意图当 selector 辅助 loss / 候选特征都失败，
> 但那测的是「意图能不能改进动作预测」，没有直接测「意图本身可不可预测」。
> 本轮直接回答后者，并额外检验**队伍历史倾向**是否有增量。

## 1. 任务与数据

- 标签：`runs/intent_labels.pt`，10 类弱标签（PICK 5 / BAN 5），
  split = train(2026-08, 2,300) / val(2026-09, 780) / test(2026-10, 3,300)。
  只评估有标签的决策（覆盖率约 88%），按 `kind` 分 pick/ban 分别建模。
- 队伍身份：由 `mid, gno` 在 `data/processed/games.parquet` 查蓝/红队，
  用 `action_hid` 落在当日蓝方还是红方的 pick/ban 列表判断行动方。
- 最终留出：**test（10 月）**；val（9 月）作第二留出，用 train 训练。
  聚类单位 `mid`（大场），bootstrap 重抽整条大场。

## 2. 模型（只用决策时可见信息）

1. `Prior`：训练集同 phase 的标签频率（常数基线）。
2. `State`：可见前缀特征上的多项 logistic（phase、步号、我方/敌方已选/已禁数量、
   各自的 meta pick/ban 均值、我方配合/敌方克制均值、角色覆盖、能力相似、
   对手已禁数等）。训练集 = train+val（评 test 时）或 train（评 val 时）。
3. `TeamHist`：该队在**严格早于当前系列日**的已标注决策上的标签频率（α=5 平滑）+ Prior。
4. `Combined`：State 特征 + TeamHist 概率作为特征。

## 3. 指标与判据

- 主指标：**macro-F1**（对 10 类等权，避免 B4/P6 大类主导）；
  次指标：balanced accuracy、multiclass log-loss。
- 两个预先声明的对比，Bonferroni α=0.025 → 用 **97.5% 聚类 bootstrap CI**：
  - `State − Prior`（可见局面本身是否有意图信号）
  - `Combined − Prior`（队伍历史是否有增量）
- **阳性**：两个 CI 下界都 > 0，且 test 与 val 的点估计同号。
- **确定性负结果**：两个 CI 上界都 < **+0.02 macro-F1**。
- **有界结论**：否则写实际 CI 上界为排除线，不得继续换模型/换特征找正结果。

## 4. 停止规则

- 只跑上述 4 个模型 × 2 个留出；不因结果微调特征、α、平滑系数或类别数。
- bootstrap 固定 2,000 次；不因 CI 跨零加次数。
- 正负都写 `reports/dev6_opponent_intent.md` + JSON，并更新实验总账与 README。
- 不写「预测对手意图就能赢」——本项目尺子只测「像不像/可不可预测」，不是胜率。

## 5. 诚实边界（预注册时已知）

- 标签由动作反推（top-20% 相对排序 + 优先级），有噪声且与动作强相关；
  可预测性上限受标签质量约束，不能当成教练真实意图的独立证据。
- test 只有约 41 个大场、2,900 个有标签决策；聚类 bootstrap 的 CI 会是主要判据，
  不把点估计当定论。
- 队伍历史只覆盖 8–10 月，不能代表长期队伍风格。

## 6. 复现命令（实现后填入）

```bash
python -I scripts/dev6_opponent_intent.py
```
