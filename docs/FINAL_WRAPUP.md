# KPL BP 项目收尾总结

> 2026-11-22。本文汇总截至目前的全部研究方向与判定，作为阶段性收尾。
> 所有结论均可追溯到仓库内已有的预注册协议与机器报告；不把代理指标写成胜率。

## 1. 一句话结论

**"描述教练怎么选"（模仿轨道）有可复现的正结论并已落地成系统；
"应该选什么"（价值/搜索/RL 轨道）在当前数据下不可识别，八条预注册路线全部关闭。**

根因不是模型不够大、搜索不够深，而是**没有可信价值尺子、没有对手标签、
教练动作是重建的、版本漂移剧烈**。判定分三层（详见 `BP_RESEARCH_SYNTHESIS.md` §0）：
- A 一致率（与教练动作的一致程度）——本项目所有正结论都在这一层；
- B 决策质量（某动作"更好"）——无可信价值模型，不可测；
- C 实战胜率——无在线/OPE（IPS ESS 1–2/165），不可测。

## 2. 八条关闭路线的判定（核心工作）

| # | 路线 | 主判据 | 判定 |
|---|---|---|---|
| 1 | 成对分路胜率反事实 | A1 r=+0.011 CI [−0.075,+0.111] | FAIL — `reports/counterfactual_signal.json` |
| 2 | 2-英雄组合胜率 + 预测胜负 | A1 r=+0.006 p=0.89 | FAIL — `reports/combo_counterfactual_signal.json` |
| 3 | 组合胜率 + 专家对齐去混杂 | D1 PASS（0.0979）；**Gate B FAIL**（ΔNLL +0.056 [0.022,0.142]） | FAIL — `reports/gate_b_combo.md` |
| 4 | KPL 同系列赛换人因果匹配 | 2,028 对里仅 **1 对**只换 1 人 | FAIL — `reports/counterfactual_next_directions.md` |
| 5 | 对局内过程特征（推塔等） | 处理价值 D1=0.0025 CI 跨零；覆盖仅 590 场 | FAIL — 同上 |
| 6 | 单英雄"版本答案"（高ban高胜率低pick） | 小样本显著（p=0.023），扩大覆盖 16→56 后消失（p=0.414） | FAIL — `reports/version_answer_full.md` |
| 7 | 分轮次禁用率 → selector | 描述性极强（p=1.3e-35），但 A1 训练 ΔTop-3 +0.30pp CI 跨零、1/4 seed | FAIL — `reports/round_ban_a1.md` |
| 8 | KPL 选手英雄池 → selector | as-of 登场次数接入（覆盖100%），ban ΔTop-3 **−0.85pp CI [−1.58,−0.06] 显著负向** | FAIL — `reports/player_pool_a1.md` |

八条路线从不同角度试图从 BP/阵容统计中提取因果价值信号或改进 selector，全部失败。
路线 7、8 尤其重要：它们证明「与教练行为相关的统计量/合理先验 ≠ 能改善 selector 训练」，
路线 8 甚至是显著负向（选手池特征干扰了 selector），与路线 3（combo D PASS 但 Gate B FAIL）同构。
**结论：阵容统计对职业赛胜负的解释力本就很弱**（draft-only AUC≈0.52），
胜负主要由对局内执行决定，而这部分数据当前不可得。

### 关键的方法论教训（可复用）

1. **循环论证陷阱**：camp 英雄榜的 win_rate 就是从这批 KPL 对局算出来的。
   用它"预测"同批对局胜负必然正相关——必须用时间分离（t 赛事统计 → t+1 对局）才有效。
2. **选择效应陷阱**：路线 6 在 top16 高ban英雄上显著，扩到 56 英雄后消失——
   小样本显著极可能是选择效应，扩大覆盖是验证信号真实性的必要步骤。
3. **未来信息泄漏**：对局内过程指标（经济/推塔）只能当历史标签，不能当 BP 时刻输入。
4. **报告覆盖事故**：`validate_expert_alignment.py` 曾把所有标签集写到同一报告路径，
   一次探索性运行覆盖了预注册结果，被综述误读为"协议矛盾"。已改为按标签 stem 写 sidecar（commit `30d6163`）。

## 3. 已经落地并有效的部分（模仿轨道）

| 资产 | 证据 |
|---|---|
| 60 天近期窗口先验（冠军模型） | Top-3 0.283–0.290，稳定优于所有复杂模型；盲测 BO7 vs 无策 +12.07pp — `reports/bo7_blind_oos.md` |
| 全局 BP 规则约束 | 关掉后 Top-3 −7.6pp、NLL +0.19 — `algorithm_panorama` §4 |
| 序列信号（GRU/DRON） | ΔTop-3 +3.14/+3.39pp — `bench_p3/CONCLUSION.md`、`bench_seq_opponent/CONCLUSION.md` |
| 系列 DP 用已用池 | ΔTop-3 +2.83pp — `bench_p3/CONCLUSION.md` |
| 统一评测 harness + 聚类 bootstrap | 可复用基础设施；S7 全量复验把单 seed 正信号降级为负的范例 — `bench_s7_confirm/CONCLUSION.md` |
| LP/博弈求解器 | CP-SAT 与 ILP 逐点相同；求解器不是瓶颈 — `bench_p3/CONCLUSION.md` |
| 官网关系 KB | 804 边 + 134 能力条，忠实审计通过；但仅作描述卡片，不能当监督/理由 — `pr1_review/verdict.md` |
| Draft server / 解释通道 | `explain.py` 已接入；盲评口径是"进入专家正确集合"而非胜率 |

## 4. 仍然开放的研究问题（按可行性排序）

详见 `BP_RESEARCH_SYNTHESIS.md` §3。摘要：

- **Q1 版本机制**（现有数据）：已完成 4 起点滚动检验，H1/H2 均 no_evidence——窗口红利不是跨期稳定常量。
- **Q2 时序信号来源分解**（现有数据）：DRON 去队伍条件频率 + GRU 融合窗口先验，4 seed + 5,000 bootstrap。**未做**。
- **Q3 标签噪声稳健性**（现有数据）：在唯一有真实逐手 bp_list 的 127 局上重跑关键算法，量化重建标签的偏差。**未做**。
- **Q4 可信价值评估器**（需新数据）：目标 300–1,000 局 minute 快照；在此之前不要重开搜索/RL/OPE。
- **Q5 对手响应可识别性**（需新数据）：需按阵营标注的对手下一手标签。
- **Q6 解释有效性**（需先修 KB）：KB 密度 4.5%，当前做 CoT 监督会编造理由。

## 5. 数据资产（全部保留，可复现）

```
数据产物
  data/processed/tyzy_heroes.parquet              134 英雄站点元数据
  data/processed/tyzy_pair_stats.parquet          40,206 行成对胜率
  data/processed/tyzy_combo_winrates.parquet      352 对真实组合胜率（中位 3,409 场）
  data/processed/combo_counterfactual_labels.parquet  27,866 行反事实标签
  data/processed/tyzy_public_games.parquet        589 场含完整阵容的大盘对局
  data/processed/tyzy_ingame_camps.parquet        1,179 阵营对局内统计
  data/processed/hero_event_stats.parquet         165 event-hero 行（56 英雄，赛事级三率）

核心脚本
  scripts/scrape_tyzy_*.py / build_*counterfactual.py / validate_*signal.py
  scripts/validate_expert_alignment.py            去混杂检验（已修复报告覆盖 bug）
  scripts/evaluate_gate_b.py                      Gate B 配对评估
  scripts/mine_swap_cases.py / diagnose_swap_feasibility.py   换人案例可行性
  scripts/test_version_answer*.py                 版本答案假设（含扩大覆盖重测）
  scripts/build_*figures.py                       汇总图

协议与报告
  docs/agent_counterfactual_value_prereg.md       路线1协议（FAIL 归档）
  docs/agent_combo_counterfactual_prereg.md       路线2协议（FAIL 归档）
  docs/agent_combo_expert_alignment_prereg.md     路线3协议（D PASS / Gate B FAIL 归档）
  reports/tianyuan_counterfactual_final.md        路线1-3 最终结论 + 汇总图
  reports/counterfactual_next_directions.md       路线4-5 可行性评估
  reports/version_answer_final.md                 路线6 最终结论（含反转）
  docs/BP_RESEARCH_SYNTHESIS.md                   六层研究综述 + 开放问题（已修正 §5）
  docs/figures/counterfactual_summary.png         三路线汇总图
  docs/figures/version_answer_coverage.png        扩大覆盖后信号消失对比图
```

## 6. 边界与禁止表述

- 所有结论只在 **A 一致率**层；禁止"超越教练 / 提升胜率 / 因果"表述。
- 允许："对齐当前版本专家决策 / ban 决策反映的版本强势 / 描述性关联"。
- 只使用 2026 赛事；2025 年对局全部排除（英雄/版本可能已变动）。
- 时间快照 2026-11，与历史对局不同期，只能说当前版本对齐。
- 任何新路线必须有结果前的预注册判据，事后不得放宽。

## 7. 下一步（待决策）

现成可做（模仿轨道）：Q2 时序信号来源分解、Q3 标签噪声审计。
需新数据（长周期）：Q4 可信价值评估器（解锁搜索/RL/OPE）、Q5 对手响应标签。
已选择"先整理收尾"，本文即交付；后续方向另议。
