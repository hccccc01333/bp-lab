# Group DRO 跨赛事泛化实验：结论（2026-11-20）

> 预注册：[docs/group_dro_protocol.md](../docs/group_dro_protocol.md)。
> 主结果：[R 单 seed](group_dro_results_R.md) /
> [R 双 seed 合并](group_dro_results_R_multiseed.md) /
> [F 前向链](group_dro_results_F.md)。
> 机器结果：`reports/group_dro_results_*.json`。
>
> **口径提醒**：所有指标都是「教练动作 Top-3 一致率」，不是胜率、不是策略强度、不是 UTILITY。
> 本实验不改部署，也不验证 CFR / PSRO / GFlowNet 等需要可信博弈效用的方向。

---

## 1. 一句话结论

**在严格时间外切分（R）下，静态赛事逆频率再平衡（GroupBalance）让最差赛事段 Top-3 提升
+1.52pp（95% CI [+0.65, +2.39]，5/5 折为正，双 seed 复核）；自适应 GroupDRO 只给出
+0.92pp 且 CI 下界跨 0；样本级 CVaR 稳定大幅变差。**
但把测试换成「完全未见过的赛事」（F）后，GroupBalance 的增益消失（−0.11pp，2/6 折），
GroupDRO 的点估计为 +2.15pp 但 CI 仍跨 0（4/6 折）。
因此本轮只能说：**赛事再平衡对「同赛事跨时段」的最差分段有效，对「全新赛事」的外推没有稳定证据。**

## 2. 实验设计摘要

- 数据：8 个五 Ban 赛事、58,280 个决策、124 英雄；只使用专家动作标签。
- 分组：`league_id`（赛事）。
- R（主）：5 个滚动起点，train=切点前全部赛事，test=切点后全部赛事（累积窗口），
  val=train 末尾 10% 系列赛；主指标 = test 内最差赛事段 Top-3。
- F（副）：按赛事前向链 6 折，train=更早赛事，val=前一赛事，test=当前赛事（完全未见赛事）。
- 臂：ERM / GroupDRO(η=0.05) / CVaR(α=0.10) / GroupBalance（组均值等权）。
- 统一 `DraftPolicy`、batch=128、lr=1e-3、2500 step 预算、按 val 平均 CE 早停；
  R 的 ERM/GroupDRO/GroupBalance 用 seed 42+43 复核，CVaR 与 F 为单 seed。
- 统计：折级配对差值 + 5,000 次 cluster bootstrap（按切点/赛事重采样，不是决策级）。

## 3. 主协议 R（双 seed 合并，5 折）

| 臂 | worst-group Δ Top-3 | 95% CI | 正折 | overall Δ Top-3 | 95% CI |
|---|---:|---:|---:|---:|---:|
| **GroupBalance** | **+1.52pp** | [+0.65, +2.39] | **5/5** | **+1.20pp** | [+0.53, +1.86] |
| GroupDRO | +0.92pp | [−0.03, +1.72] | 4/5 | +0.79pp | [+0.02, +1.57] |
| CVaR（单 seed） | −6.86pp | [−10.21, −3.96] | 0/5 | −7.51pp | [−10.22, −5.10] |

按预注册规则（≥4/5 为正且 CI 下界 >0，总体下降不超过 1pp）：

- **GroupBalance：通过**，是最稳的一臂；两个 seed 各自单独看也均为 5/5 为正
  （seed42 +2.05pp [+1.27,+2.88]；seed43 方向与量级一致）。
- **GroupDRO：未通过**。单 seed 42 曾给出 +1.51pp [+0.09,+3.33]、
  满足规则，但 seed 43 只有 +0.32pp [−0.68,+1.45]、3/5 为正；双 seed 合并后 CI 下界
  落在 0 以下。**这正是「单 seed 正结果不可直接采信」的实例。**
- **CVaR：明确负向**，worst 与 overall 都稳定变差约 7pp。

## 4. 副协议 F（单 seed，6 折，完全未见赛事）

| 臂 | overall Δ Top-3 | 95% CI | 正折 |
|---|---:|---:|---:|
| GroupDRO | +2.15pp | [−0.07, +4.74] | 4/6 |
| GroupBalance | −0.11pp | [−1.52, +1.55] | 2/6 |
| CVaR | −7.98pp | [−11.67, −4.76] | 0/6 |

F 只有 1 个测试赛事，因此无法测「最差赛事段」；它只回答「总体 Top-3 是否外推」。
结果是：**R 的 GroupBalance 红利没有平移到全新赛事**，而 GroupDRO 的点估计虽为正、
折级符号也不稳定（F_3/F_6 为负），CI 跨 0，按规则仍是 no_evidence。

## 5. 机制解释与边界

1. GroupBalance 等价于按赛事样本量取倒数加权；R 里最差段几乎总是样本量最小的
   26 年总 / 26 夏季赛后段，因此「抗最差赛事」在这个协议里很大程度就是
   **给小赛事更多训练权重**。这与 `reports/league_cutoff.md` 的「旧数据拖累」结论方向一致，
   但机制不同：那里是切掉旧数据，这里是重新分配权重。
2. F 里测试赛事完全不在训练集中，小赛事本身也换成了另一个赛事，逆频率先验不再对应
   「测试中最差赛事」，红利因此消失。这解释了两个协议的分歧，而不是互相矛盾。
3. CVaR 取 batch 内最差 10% 样本，在专家动作标签中把大量「教练自己也可能有歧义」的
   决策当成 hardest examples 过度加权，稳定损害模仿精度；这不是价值函数问题。
4. 组标签只按赛事；版本阶段 / BO 赛制交叉组未纳入（避免多重比较）。
5. R 按日期切分会让部分赛事跨切点同时出现在 train 与 test，但**系列赛完全不重叠**；
   「最差赛事」应理解为测试窗口内的赛事分段。协议 §10 已补充该观察。
6. `DraftPolicy` 是集合式浅模型（full-hero Top-3 约 20–25%），与部署 selector
   （序列 + 宽候选池，Top-3 约 50%）不同架构，**不可直接平移到部署**。
7. 预注册 §8 的 η/α 敏感性扫描本轮未运行；它不参与判定，不影响上述结论。

## 6. 判定与下一步

- **研究判定**：跨赛事分布鲁棒 BP 决策学习的第一轮给出「有限正向」——只在时间窗口内的小赛事分段上，
  简单赛事再平衡能稳定改善最差段；自适应 DRO 与 CVaR 都没有可靠增益。
- **不建议部署**：没有胜率证据，且架构与 selector 不同；若要平移，需在 selector 上
  用同样的 R/F 协议重跑，并先补齐 F 的双 seed。
- **后续实验**：
  1. GroupBalance + 指数时间衰减的组合（两者机制正交）；
  2. 把 group 改成 `赛事 × 版本阶段`，检验是否需要更细的鲁棒单元；
  3. 若要在 selector 上做，必须先冻结候选池与 base logits，避免权重改动与池子改动混淆。
- **不要据此启动博弈论扩展线**：本实验没有建立可信博弈效用，CFR+/PSRO 仍不作收益结论。

## 7. 复现

```bash
# 主协议 R：seed 42（全臂）
.venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py --protocol R --seeds 42 \
  --steps 2500 --report reports/group_dro_results_R.json
# seed 43 复核（主对比 + 胜出臂）
.venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py --protocol R --seeds 43 \
  --arms ERM GroupDRO --report reports/group_dro_results_R_seed43.json
.venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py --protocol R --seeds 43 \
  --arms GroupBalance --report reports/group_dro_results_R_seed43_balance.json
# 合并双 seed 并重算 cluster bootstrap
.venv_llm\\Scripts\\python.exe -I scripts/combine_group_dro_seeds.py \
  reports/group_dro_results_R.json reports/group_dro_results_R_seed43.json \
  reports/group_dro_results_R_seed43_balance.json \
  --out reports/group_dro_results_R_multiseed.json \
  --report reports/group_dro_results_R_multiseed.md
# 副协议 F：分两段跑（单 seed）
.venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py --protocol F \
  --folds F_2 F_3 F_4 --report reports/group_dro_results_F.json
.venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py --protocol F \
  --folds F_5 F_6 F_7 --report reports/group_dro_results_F.json --resume
# 单元测试
.venv_llm\\Scripts\\python.exe -I -m pytest tests/test_group_dro.py -q
```
