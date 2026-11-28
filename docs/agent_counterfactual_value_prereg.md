# 天元之弈反事实价值信号实验协议（预注册，结果前写死）

> 2026-11-20。本文在**运行任何信号检验 / 训练实验之前**写定研究问题、口径、判据与停止规则。
> 任何阈值 / 指标 / 判据的修改必须在 §8 变更日志记录，且只能影响其**之后**的运行；
> 不得在看到结果后回改判据来"救活"一个负结果。
>
> 前置证据链：
> - `docs/decision_quality_ground_truth.md`：设计师结构化价值与真实胜负 **r = −0.0044**，
>   CI 含 0；结论是"真正要突破，需要一个经过赛事结果验证的 lineup→win 评估器"。
> - `docs/agent_l2_soft_labels.md`：可见信息构造的软标签 L2 **FAIL**（NLL 恶化、Top-3 −5pp）。
> - `reports/calibration_loto.md`：第 0 步固定尺子（候选集 softmax、LOTO 8 赛事、
>   赛事簇配对 bootstrap、Bonferroni m=4 → 98.75% CI）。
> - `docs/tianyuan_counterfactual.md`：本数据源的管线与 API 边界（数据已抓取，未做任何信号检验）。

## 1. 研究问题与动机（一句话）

前两条路线失败的根因是"应然价值"没有赛事结果验证。本站提供**真实对局大样本**的成对胜率
（协同 / 克制），是第一个可能携带 lineup→win 信号的外部评估器。本实验检验：该信号能否
(a) 在 KPL 赛事结果上显示出可测的预测力；(b) 若显示，能否作为 PPO 的终局辅助 reward 提升
选择器的概率分配质量而不牺牲排序质量。

## 2. 假设（可证伪，分两道闸）

### Gate A：离线信号检验（先做，不通过则不训练）

- **A1（主）**：终局阵容的 `value_margin = mean(value_blue) − mean(value_red)` 与本局蓝方获胜
  正相关，赛事簇配对 bootstrap 的 **98.75% CI 下界 > 0**。
  （对照：设计师价值 r = −0.0044，CI [−0.0118, +0.0021]。）
- **A2（次）**：教练最终选出的英雄在终局上下文中"高于候选池均值"的比例 **> 50%**，
  且 98.75% CI 下界 > 0.50。（对照：设计师价值 46.8%，≈随机。）
- **A3（守护）**：≥90% 的 2026 KPL 对局中，10 个英雄全部在站点池内且成对样本合计 ≥100。

Gate A PASS ⟺ A1 ∧ A2 ∧ A3 同时成立。任一失败即关闭本路线，不进入 Gate B。

### Gate B：PPO 终局辅助 reward（仅当 A PASS）

- **B1（主）**：相对 control 臂，候选集 softmax 的 **ΔNLL < 0 且 98.75% CI 上界 < 0**。
- **B2（次）**：**ΔECE ≤ 0**（方向正确即可，不要求 CI 显著）。
- **B3（守护）**：**ΔTop-3 ≥ −1.0pp**。

Gate B PASS ⟺ B1 ∧ B2 ∧ B3 同时成立，且 ΔNLL 符号在 **≥6/8** 个赛事为负。

## 3. 数据与口径（固定，不得临场更换）

| 项 | 固定值 |
|---|---|
| 数据快照 | `data/processed/tyzy_pair_stats.parquet`（抓取于 2026-11-20，30 天窗口）；SHA256 `BBB1031...07341` |
| 标签快照 | `data/processed/counterfactual_labels.parquet`；SHA256 `670DFF0F...650C3` |
| KPL 对局 | 2026 年、5-ban、10 人阵容完整；`data/processed/games.parquet` |
| 价值函数 | `CounterfactualValue.load()`；`value(h) = 0.5·syn + 0.5·cnt`，样本上限 3000 |
| 终局 margin | `auxiliary_reward(model, blue, red)`：两队各 5 人 value 均值之差，中心在 0 |
| 切分 | LOTO 8 赛事（与第 0 步同一 yardstick）；val = 相邻赛事，不作为训练 |
| 过滤 | `label==-1`（专家动作在 wide 池外）与 league `20240004` 排除（与第 0 步一致） |
| 不确定性 | 赛事簇配对 bootstrap（8 簇），Bonferroni α=0.05/4 → **98.75% CI** |
| 温度 | 所有臂 T=1，不做温度缩放（避免把校准收益归因到后处理） |

### 3.1 时间泄漏说明（必须显式承认）

站点数据是 2026-11 的 30 天窗口，用于标注 2026 全年 KPL 历史对局，存在**用后期大盘标注早期对局**的
时间错位。这是本数据源的固有属性，不通过重切分"修正"。因此：
- A1/A2 的结论只能表述为"当前版本大盘胜率与历史 KPL 结果的对齐程度"，**不是因果**；
- 若 A1 通过，需在 §5 消融中额外报告"仅 2026-08 之后对局"的子集，检查符号是否稳定；
- 不允许把该结果表述为"提升了胜率"。

### 3.2 反事实标签的使用边界

`counterfactual_labels.parquet` 的上下文含终局全部 10 人，**只能用于终局 reward / 离线诊断**，
不得作为逐步 (step-level) 监督信号——那会把未来选人信息泄漏给策略。

## 4. Gate A 执行口径

1. 对每局 2026 KPL 对局计算 `value_margin_blue` 与 `blue_win`。
2. A1：`scipy.stats.pointbiserialr` 的点估计 + 赛事簇 bootstrap 的 98.75% CI。
3. A2：每个 pick 决策，候选池 = 同位置 2025-26 出场 ≥10 次的英雄；统计专家选择 value
   高于候选池均值的比例 + 同样的赛事簇 CI。
4. A3：覆盖率按对局计，分母 = 全部 2026 5-ban 对局。
5. 结果写入 `reports/counterfactual_signal.json` / `.md`，与本协议一同存档。

## 5. Gate B 执行口径（仅 A PASS 后运行）

| 项 | 固定值 |
|---|---|
| 基线 control | `scripts/train_rl.py`，配置完全复用 `runs/ppo/main_bo7_seed0/train_config.json`，**不启用** `cf_weight` |
| 实验臂 | 同配置、同 seed、同预算，仅新增终局 reward 项 `cf_weight × auxiliary_reward(...)` |
| `cf_weight` | **0.3**（结果前固定，不调参；调参只能作为 §6 消融） |
| 训练预算 | 120 updates × 16 episodes/udpate，1 seed（0）初筛；若通过再补 seed 1/2/3 |
| 评估 | 复用 `scripts/evaluate.py` 的 LOTO 候选集 softmax 口径，与 control 臂配对 |
| 判据 | 同 §2 B1/B2/B3；1-seed 通过必须 4-seed 合并 CI 上界仍 < 0 才进入部署讨论 |

## 6. 对照与消融（仅当主实验 PASS 才做）

- **C1 `cf_weight` 敏感性**：{0.1, 0.3, 1.0}，只报告，不参与 PASS/FAIL。
- **C2 时间子集**：仅 2026-08 之后对局重算 A1，检查符号稳定性（§3.1）。
- **C3 分项**：只用 synergy / 只用 matchup 分别重算 A1，判断信号来自协同还是克制。
- 消融不参与判定，只用于解释机制。

## 7. 停止规则（预注册）

1. Gate A FAIL（A1/A2/A3 任一失败）→ **关闭本路线**，不进入 PPO，不再投入；
   与 L2 FAIL、意图特征 4-seed 归零同样处理。
2. Gate A PASS 但 Gate B FAIL / 4-seed 复验失败 → 视为抽样波动，关闭路线。
3. 任何结果都不授权"超过教练 / 提升胜率"的说法；尺子始终是校准尺子 + 赛事结果对齐。
4. 若 A1 显著但 A2 不显著（信号只预测胜负、不像教练）→ 不自动关闭，但只能作为
   "评估器"用途，不得接进 selector；需另写新协议。

## 8. 变更日志

| 日期 | 变更 | 原因 |
|---|---|---|
| 2026-11-20 | 初版协议；在数据抓取完成后、任何信号检验 / 训练之前写死 | 预注册纪律：判据先于结果 |
| 2026-11-20 | 明确两道闸：A 为离线信号检验，B 为 PPO 辅助 reward | 前置证据显示"应然价值与胜负零相关"，必须先验证新信号再谈训练 |
| 2026-11-20 | 明确反事实标签只能用于终局 reward，禁止逐步监督 | 标签上下文含终局 10 人，逐步使用会泄漏未来信息 |
| 2026-11-20 | 显式记录大盘窗口与 KPL 历史对局的时间错位，不作修正 | 数据源固有属性；限制结论表述，不事后换切分 |
| 2026-11-20 | **结果已出，判定 GATE A FAIL**（A1 r=+0.0109，CI [−0.0752,+0.1114] 含 0；A2=0.544，CI [0.492,0.586] 含 0.50；A3 PASS）。判据 / 阈值未改，按 §7.1 关闭路线，不进入 Gate B | 记录终局；见 `reports/counterfactual_signal.md`。无事后放宽，不做消融 |

## 10. 结果归档

见 `reports/counterfactual_signal.json` / `.md`。2026 年 5-ban 对局 1,476 局 / 5 赛事。

- A1 FAIL：r=+0.0109（点估计略优于设计师价值的 −0.0044，但 CI 含 0，p=0.68）。
- A2 FAIL：54.4% 高于候选池均值（优于设计师的 46.8%，但 98.75% CI 下界 0.492 < 0.50）。
- A3 PASS：覆盖率 100%。
- 按 §7.1 关闭路线；标签与管线仍保留为数据资产，不接进训练。

## 9. 复现命令（脚本待实现，先写在这里锁定口径）

```bash
# Gate A
python scripts/validate_counterfactual_signal.py \
  --pairs data/processed/tyzy_pair_stats.parquet \
  --games data/processed/games.parquet --year 2026 --bootstrap 10000

# Gate B（仅 A PASS 后）
python scripts/train_rl.py --cf-weight 0.3 --seed 0 \
  --config runs/ppo/main_bo7_seed0/train_config.json
python scripts/evaluate.py --cf-weight 0.3 --mode loto
```
