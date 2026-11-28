# P1 A05 机制消融协议（V1）

状态：**预注册、默认 dry-run**。本协议只授权在现有 V4 `NOV_BLIND` 同一留出队列上做机制消融；它不构成独立外部验证，也不授权生成未来数据。

## 1. 研究问题

在任务、候选池、验证集、测试集、优化器、batch size 与 seeds 完全相同的条件下：

1. 有序 action prefix 对 A05 的行为克隆质量是否必要？
2. 训练 batch 的随机顺序是否改变结论？
3. 固定训练轮数与基于验证集 NLL 的 early stopping 是否改变结论？
4. 这些变化是否同时反映在 Top-1、Top-3、NLL 与 ECE 上？

## 2. 数据与匹配预算

- 语料与切分：`research/benchmarks/rolling.py` 的 `NOV_BLIND`，`asof_full`，`rework_tier_b`。
- Train：2026-09-01 之前；Val：2026-09-01 至 2026-10-01；Test：2026-11-01 至 2026-12-01；as-of 为 2026-11-30。
- 所有 cell 共用同一 train/val/test 对象与顺序；测试集为 880 个决策、11 个 series。
- 训练预算：全部可用 train（最多 50,000；当前 44,188），batch size 32。
- Seeds：42、43、44。每个 seed 的初始化与 shuffle RNG 仅由该 seed 决定。
- 超参：`d_model=32`、`n_layers=1`、`nhead=2`、`max_len=12`、Adam `lr=1e-3`。
- Early stopping：最多 12 epoch，patience 2，`min_delta=1e-4`，监控合法候选掩码后的验证 NLL，并恢复最佳 epoch。

## 3. 因子矩阵

### 特征模式

- `full`：有序 prefix + pooled draft context；保留历史 A05 行为。
- `context_only`：移除显式有序 prefix 与 prefix 长度信号，但**保留 pooled context**。注意：`draft_context()` 中的 step、pick/ban 数量和角色聚合本身也是 draft 状态派生量，因此该模式是“显式序列 vs 池化状态”，不是“有 prefix 信息 vs 完全无 prefix 信息”。
- `prefix_only`：保留有序 prefix 与 prefix 长度信号，将 pooled context 向量置零。

### 训练顺序

- `fixed`：历史固定顺序，不 shuffle。
- `shuffle`：每个 epoch 使用 seeded `torch.randperm` 重排训练任务；验证与测试顺序不变。

### 训练日程

- `fixed_4`、`fixed_8`、`fixed_12`：同一 12-epoch 轨迹上的固定 checkpoint。
- `early_stop`：独立拟合，按验证 NLL 选择最佳 checkpoint。

完整矩阵为 3 特征 × 2 顺序 × 4 日程 = 24 cells；每 cell 3 seeds，共 72 个归档结果。固定 checkpoint 共享每条 12-epoch 轨迹，early stopping 独立运行，因此实际训练轨迹为 36 条。

## 4. 指标

所有预测都使用 `full_legal_pool` 与合法概率分布，不读取 A01 预测，也不允许 baseline fallback。

- Micro Top-1 / Top-3：逐决策等权。
- Micro NLL：合法候选掩码后的逐决策平均。
- Top-class ECE：10 个等宽 confidence bin；micro 在每个 bootstrap resample 内重算。
- Series-macro：先逐 series 计算同一指标，再对 series 等权；ECE 先逐 series 重算。

Top-1/Top-3 越高越好；NLL/ECE 越低越好。指标衡量教练动作一致性与概率质量，不是胜率或线上因果增益。

## 5. 对比与主终点

对比方向统一为 **treatment − control**：

1. 主对比：`full − context_only`，fixed order，fixed epoch 8，micro Top-3。
2. `full − prefix_only`，fixed order。
3. `shuffle − fixed`，full features。
4. `full − context_only`，shuffle order。
5. `full − prefix_only`，shuffle order。
6. 在 full features 下，`fixed_4 − fixed_8`、`fixed_12 − fixed_8`、`early_stop − fixed_8`，分别对 fixed 与 shuffle 两种顺序运行。

日程对比在每个固定日程内运行；early stopping 另与同一特征/顺序的 fixed epoch 8 对比。

主终点若 Holm 调整后显著且方向为正，只支持“显式有序序列在既有 V4 留出队列上增加行为克隆信息”。它不支持对所有 prefix 派生信息做因果归因，也不支持跨未来窗口的普适性。

## 6. 不确定性

- 外层按 model seed 重抽样，内层按 series 整簇重抽样；每个内层 series 保留该 seed 下全部决策。
- 所有对比臂与指标在同一 family 内使用相同 draws，保持配对。
- 每个 schedule × aggregation family 内，对该 schedule 可用的对比 × 4 个指标做 Holm step-down，α=0.05。
- 默认 1,000 次 bootstrap，seed 42。
- 不把“8 个训练 seed 的稳定性”称为独立外部验证；真正独立复验仍需 P2 的未来窗口。

## 7. 运行与产物

```powershell
# 只打印冻结计划，不训练、不写文件
python -m research.experiments.a05_ablation

# 运行层 smoke（非确认性证据）
python -m research.experiments.a05_ablation --smoke --run

# 完整确认性矩阵
python -m research.experiments.a05_ablation --run
```

产物位于 `reports/a05_ablation/`：共享 cohort、逐决策指标、每个 arm/seed 的概率与排名、每个 cell 的 torch checkpoint、逐 seed 与跨 seed 指标、paired bootstrap/Holm 对比、`protocol.json`、`results.json`、`report.md` 与逐轨迹运行记录。Git、输入语料、源码 SHA-256 与 cohort SHA-256 均写入 protocol。

Smoke、减少 train 预算、减少 seeds 或改变 bootstrap 次数都标记为非确认性 override，不得用于确认性结论。

## 8. 已知边界

- 同一 `NOV_BLIND` 队列上的多 cell 比较是机制消融，不是新数据验证。
- 候选池始终为完整合法池；不能与 `pool_topk=15` 的历史部署结果直接比较。
- ECE 与 NLL 改善不必然转化为胜率改善。
- 当前没有 2026-12 至 2027-02 的真实未来窗口，P2 独立复验保持 blocked。
