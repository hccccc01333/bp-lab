# L2 软标签实验协议（预注册，结果前写死）

> 2026-11-20。本文在**运行任何软标签实验之前**写定研究问题、口径、判据与停止规则。
> 任何阈值 / 指标 / 判据的修改必须在 §7 变更日志记录，且只能影响其**之后**的运行；
> 不得在看到结果后回改判据来"救活"一个负结果。
> 前置证据链：`docs/agent_v41_draft_foundation.md`（B0 FAIL，容量路线关闭）、
> `reports/dev2_entropy_ceiling.md`（后段 Pick 可达上限 17–23%）、
> `docs/decision_quality_ground_truth.md`（结构化价值 vs 胜负 r=−0.0044）、
> `docs/agent_intent.md`（意图两条接法均失败）、
> `reports/calibration_loto.md`（第 0 步固定尺子）。

## 1. 研究问题与动机（一句话）

当前 selector 用 one-hot 交叉熵，强迫模型把概率质量压在单一英雄上；但后段 Pick 的
Bayes Top-1 上界只有 17–23%，说明同一局面本就有多个合理答案。**问题不是"预测得不够准"，
而是目标函数与真实的多模态分布不匹配**。本实验检验：把 one-hot 目标换成由可见信息
估计的经验条件分布（软标签），能否改善**概率分配质量**（NLL / ECE），而不牺牲排序质量。

## 2. 假设（可证伪）

- **H1（主）**：软标签训练的模型，其候选集 softmax 的 NLL 低于 one-hot 基线。
- **H2（次）**：ECE 不高于基线（校准不恶化）。
- **H3（守护）**：Top-3 不低于基线 −1.0pp（排序质量不被牺牲）。

三者是**合取**关系：任一失败即该假设不被本项目数据支持。

## 3. 口径（复用第 0 步尺子，不得临场更换）

| 项 | 固定值 |
|---|---|
| 数据 | 58,880 决策 / 124 英雄，5-ban 模板 |
| 基线 | **control 臂**：同架构 `small_config` / 同 data / 同 250-step 预算 / 同 seed 的 one-hot CE（唯一变量是目标函数）；冻结 v12 logits 仅作外部参照，不参与配对判定（见 §7 变更日志） |
| 软标签 q 的来源 | 仅用可见信息估计：联赛×月份（patch）×相位×决策步号的经验动作分布；训练折内 as-of 估计，val/test 折完全不外泄 |
| 过滤 | `label==-1`（专家动作在 wide 池外）与 league `20240004` 排除（与 `evaluate_calibration_loto.py` 一致） |
| 主指标 | 候选集 softmax 的 NLL（越低越好） |
| 次指标 | ECE（top-class 置信度校准，10 桶）；熵（歧义代理，仅描述） |
| 守护指标 | Top-3 |
| 切分 | LOTO 8 赛事（与 B0 同一 yardstick）；val = 相邻赛事；不作为训练 |
| 不确定性 | 赛事簇配对 bootstrap（8 簇），Bonferroni α=0.05/4 → 98.75% CI |
| 温度 | L2 与基线**都不做**温度缩放（T=1），避免把校准收益归因到后处理；温度只作为第 0 步的诊断 |
| 训练预算 | 与 B0 一致：250 steps，batch 256，rank_coef 0.2，1 seed（42）初筛 |

### 3.1 为什么 q 这样构造

dev2 已证：第 1 局第 1 手，一个只看「联赛 + 月份」的众数预测器就能到 36.65% Top-1
（LOO 无偏），高于 selector 全阶段 ban Top-1 29.5%。这说明可见信息里确实存在被
one-hot 丢弃的重复状态结构。q 只用**决策时刻可见**的维度，不含专家动作本身的泄漏；
as-of 估计保证不用未来信息。

## 4. 判据（结果前固定）

设 Δ = 软标签 − 基线（配对，按赛事簇）。

- **H1 通过**：NLL 的 Δ < 0，且 98.75% CI 上界 < 0（赛事簇 bootstrap，8 簇）。
- **H2 通过**：ECE 的 Δ ≤ 0（方向正确即可，不要求 CI 显著，ECE 估计本身噪声大）。
- **H3 通过**：Top-3 的 Δ ≥ −1.0pp（守护阈值，不是"显著不差"）。
- **L2 整体 PASS** ⟺ H1 ∧ H2 ∧ H3 同时成立，且符号在 ≥6/8 个赛事为负（NLL）。

任一不满足 → **L2 FAIL**，按 §6 停止规则处理。1-seed 初筛若 PASS，必须补 42/43/44/45
四 seed 复验，四 seed 合并 CI 上界仍 < 0 才算可进入部署讨论（与项目其他闸门一致）。

## 5. 对照与消融（若主实验 PASS 才做）

- **C1 纯熵正则**：只加 entropy bonus（无 q），检验收益是否来自"分布更平"而非 q 的结构信息。
- **C2 q 的温度**：对 q 做平滑 `q^(1/α) / Z`（α ∈ {0.5, 1, 2}），检验 q 的锐度敏感性。
- **C3 分相位**：ban / pick 分开报告（后段 Pick 才是多模态主战场）。
- 消融不参与 PASS/FAIL 判定，只用于解释机制。

## 6. 停止规则（预注册）

1. L2 FAIL（任一 H 失败）→ 关闭"软标签 / 分布匹配"这条路，不再投入；不进入教练盲评软标签（L3）。
2. L2 PASS 但四 seed 复验失败 → 视为抽样波动，关闭路线，与意图候选特征 4-seed 归零同样处理。
3. L2 通过 → 才进入 L3（教练盲评产出人类软标签），且 L3 必须在 LOTO 配对下优于 L2 基线。
4. **任何结果都不授权"超过教练 / 提升胜率"的说法**：尺子始终是"像不像教练动作 / 概率分配质量"。

## 7. 变更日志

| 日期 | 变更 | 原因 |
|---|---|---|
| 2026-11-20 | 初版协议；在第 0 步尺子产出（`reports/calibration_loto.md`）之后、任何软标签实验之前写死 | 预注册纪律：判据先于结果 |
| 2026-11-20 | **明确配对基线**：主判定用「soft − control」（control = 同架构 `small_config`、同 data、同 250-step 预算、同 seed 的 one-hot CE 臂）；冻结 v12 logits 仅作外部参照，不作配对基准 | 协议 §3 原文写「基线=冻结 v12 logits」，但 v12 是不同训练/架构，无法与 250-step 新训模型公平配对；用同预算 control 才能隔离「目标函数（one-hot vs 软标签）」这唯一变量。这是结果前的方法学澄清，阈值/指标/判据均未改 |
| 2026-11-20 | q 的构造落地：key=(league, month, phase, step)，训练折内 as-of 统计，未见 key 逐级回退 (league,month,phase)→(league,month)→(month,phase)→全局；α=1.0 主实验 | §3.1 的实现，仅用可见维度、val/test 零泄漏 |
| 2026-11-20 | CI 用 Bonferroni 98.75% 赛事簇 bootstrap（8 簇），非 95% | 与 §3/§4 一致；实现脚本内自算，不复用 95% helper |
| 2026-11-20 | 两臂统一 trainer：control 的 q=one-hot（标准 CE），soft 的 q=经验分布；同一 loss 函数 `-(q·log_softmax)`、同一 AdamW/lr/wd、同一 250-step 预算、同一 early-stop（val 上各自的 q-loss）。**不启用 rank_coef**（两臂一致） | 隔离唯一变量=目标函数。不用 B0 的 CE+rank 是因 rank 项依赖 one-hot 正样本，强行加进 soft 臂会引入非对称；两臂都不加则公平。若 soft 胜出，rank 可后续单列消融 |
| 2026-11-20 | **结果已出，判定 L2 FAIL**（ΔNLL +0.48/+0.39，CI 全正；ΔTop-3 −5.0/−10.15pp；符号 0/8；16/16 折全劣）。判据/阈值未改，按 §4/§6  Closed。H2（ECE）未测但 H1/H3 已独立决定性失败 | 记录终局；见 `reports/soft_label_l2_conclusion.md`。无事后放宽 |

## 8. 复现命令（待实现，先写在这里锁定口径）

```bash
# 第 0 步尺子（已完成；基础 python 的 torch 已修复，见本文末尾环境注）
python -I scripts/evaluate_calibration_loto.py

# L2 主实验（脚本待实现，实现后不得改本协议判据）
python -I scripts/train_soft_label_selector.py \
  --gate l2 --mode loto --seeds 42 --steps 250 --batch-size 256 \
  --q-source league_month_phase_step --alpha 1.0
```

> 环境注：基础 Python 3.12 的 `torch` 在 2026-11-19 15:34 因一次中断的 pip 安装被破坏
> （缺 `__init__.py` 等 4 个文件、dist-info 丢失）。2026-11-20 已用
> `pip install --ignore-installed --no-deps torch==2.14.0+cpu --index-url https://download.pytorch.org/whl/cpu`
> 重装并清理 `~orch` / `~unctorch` 残留，基础 `python -I` 已恢复正常。
> `pip check` = No broken requirements，v41 gate 19/19，校准脚本用基础 python 跑通。
> `.venv_llm`（torch 2.14.0+cu130）仍可用；两种解释器结果口径一致。
