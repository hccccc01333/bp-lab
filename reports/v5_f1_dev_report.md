# V5 F1 — 开发集探索结果（诚实负结果）

> 预注册见 `docs/prereg_research_lab_v5.md`。**这是开发集探索，不是独立盲测。**
> 数据：2026110101（2026-11-01）6 局 120 手，其中 86 手有专家意图标签。
> A05 对 11-01 是 OOS（训练 ≤10 月），但这不等于正式评测。

## 做了什么（工程前提已解除）

1. `research/v5/frozen_a05.py`：加载 `reports/a05_ablation/models/full__fixed__.../seed_42.pt`
   冻结权重，输出 raw logits（133 维），供残差融合 `z_final = z_A05 + λ·g_θ`。
2. `research/v5/rebuild_expert_series.py`：从 `docs/demo/demo_data.json` 按实际逐手顺序
   replay，重建 120 个 DecisionTask，**86/86 专家案例全部对齐**（不改 benchmark 核心代码）。
   - 5-ban 规则（20 手/局），BO7 换边用 demo 自带 seriesUsed 初始化；
   - 23 处 coach 决策被环境规则 6.2 判 illegal（demo 的 seriesUsed 混了 pick+ban，
     与 DraftState.used() 口径不同）——以 coach 为 ground truth 强行合法，已记录。
3. `research/v5/expert_features.py`：10 个核验过的结构化动态特征（carry_threat、
   combo_completion/denial、role_gap_fill/scarcity、strength、own_used_deny、
   opp_used_available、ban_budget_pressure、mechanism_counter），来自关系库 804 条 +
   能力表 + 滞后 meta rate，**不由 LLM 打分、不含 coach 标签、不含赛后结果**。
4. `research/v5/f1_experiment.py`：LOGO-CV 训练轻量线性排序器 w、在训练局上选 λ，
   两个实验 + 对照，聚类 bootstrap by game，Bonferroni。

## 结果

| 项 | 数值 |
|---|---|
| E00（纯 A05）Top-1 / Top-3 | 0.225 / 0.433 |
| F1（残差融合）Top-1 / Top-3 | 0.225 / 0.425 |
| F1 − E00 Top-3（聚类 bootstrap） | **−0.0002，CI [−0.0167, +0.0167]** |
| 每局选出的 λ | [0, 0, 0, 4, 0, 0]（5/6 局退化为 A05） |
| 候选发现（A05 rank>10，33 例） | 专家捞回 **6** vs 等数量随机 **4** |
| 打乱特征对照 Top-3 | 0.425（与真实特征相同） |

## 判定（按预注册 §7）

- **重排序：no_gain**。CI 跨 0，λ 大多归零，融合器自动退化为 A05。
- **候选发现：无显著增量**。专家 6 vs 随机 4，差距在极小样本内不可判定。
- 两个主比较 Bonferroni α=0.025。**不事后换指标、不调参重跑**（沿用 V3/V4 纪律）。

## 为什么会这样（诚实归因，非借口）

健全性检查显示：专家特征中唯一对 coach 动作有强区分度的是 `strength`
（coach-minus-avg +0.288，76% 正向）——而 **A05 的 logits 本就包含 meta rate，已吸收这个信号**。
专家特有的 combo（+0.007）/ mechanism（−0.047）/ carry（+0.006）区分度极弱。
也就是说：在这批结构化特征上，专家信息要么与 A05 冗余，要么太弱。
这不否定专家思维的价值——它说明**当前这种"结构化特征→线性残差"的 F1 形式
不足以捕获你定义的那种多层博弈推理**（拆组合、堵缺口、跨局封锁是条件式、局面依赖的判断，
不是线性特征加权）。41 条外部语料不可对齐（training_eligible=false）也限制了候选发现。

## 这意味着什么 / 下一步

- F1 失败不能推出"专家推理无增量"——只推出"线性残差 + 这 10 个特征"这条具体路线无效。
- 你的方案里 F4（推理引导多步搜索）和 F3（意图多任务）针对的正是线性模型捕获不了的条件式推理，
  但都需要更多对齐数据或独立意图标签（预注册 §9 已写明限制）。
- 要继续，最干净的是**补独立标注**：让教练在 A05 见过的 series（10 月 test）上标注意图，
  做真正的独立盲测；否则任何融合验证都只能停留在开发集探索。
- 本结果如实归档，不做任何胜率/质量提升声称。
