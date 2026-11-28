# Beyond Imitation: Evaluating the Limits of Draft Intelligence in Honor of Kings
# 超越模仿：王者荣耀 BP 智能体的决策能力与信息边界研究

> **文档类型 / Document type**：公开技术报告大纲 + 证据映射表（outline + evidence map），不是论文成稿。
> **状态 / Status**：草案 v0.1；所有数字均来自本仓库现有报告、findings 与预注册协议，未做任何外部推断。
> **仓库 / Repository**：`hccccc01333/draft-atlas`（Honor of Kings Ban/Pick Research Atlas）。
> **读写边界 / Scope**：本文件仅整理 `docs/papers/` 内的写作计划；不改动数据、代码、README 或其他报告。

---

## 0. 文档用途 / Purpose of this document

中文：本文件把拟写总览报告的论证结构、每节要回答的问题、逐条主张的仓库证据与强度判定事先固定下来，便于后续写作时逐条核对，避免把"教练动作一致率"写成"策略质量"，也避免把负结果或探索性结果包装成正向结论。所有表格中的数字都给出精确出处；强度标签按第 4 节的编码规则解释。

EN: This document fixes in advance the argument structure of the intended overview report, the question each section must answer, and the repository evidence and strength label for every claim. It exists to prevent "coach-action agreement" from being written as "strategy quality", and to prevent negative or exploratory findings from being packaged as positive ones. Every number in the tables has an exact source; strength labels follow the codebook in Section 4.

---

## 1. 论文定位 / Paper positioning

### 1.1 一句话定位 / One-sentence positioning

**中文**：这是一篇以**负结果与边缘结果为主体**的技术报告：在王者荣耀 KPL 职业 BP 与巅峰赛/排位大盘两条独立研究线上，行为模仿（与教练动作一致）可被稳定测量并已部署，但"应然"决策质量（阵容价值、搜索、规划、强化学习、离策略评估）在公开数据下**没有可信的正向证据**；瓶颈是可信价值评估与可观测信息边界，而不是模型容量或搜索算法。

**EN**: This is a technical report whose body of evidence is **negative and marginal results**. Across two independent research lines — KPL professional draft and the peak/ranked mass-market pool — behaviour imitation (agreement with coach actions) is measurable and deployed, whereas the normative side (lineup value, search, planning, RL, off-policy evaluation) yields **no credible positive evidence** under public data. The bottleneck is credible outcome valuation and the information boundary, not model capacity or search algorithms.

### 1.2 摘要草稿（中）/ Abstract draft (Chinese)

本仓库承载两条互不混用的 BP 研究线：KPL 职业赛事（9,857 局 / 2,571 系列赛，含逐手 `bp_list` 真值与 BO7 全局 BP）与巅峰赛/排位大盘。我们系统评估了一个"模仿—应然"双层框架。在模仿层，冻结选择器 v29/v29np 在 2026-10 留出集达到 Top-3 一致率 50.15%（相对基线 +2.30pp）；在 2026-11 总决赛期的纯 OOS 完整 BO7 盲测中（8 场 / 44 局 / 845 个有效配对决策），相对商业产品无策 D4.0 取得 Top-3 +12.1pp（系列聚类 bootstrap 95% CI [+9.88, +14.31]），但 Top-1 仅 +2.2pp。在应然层，单局胜负模拟器校准良好（ECE 0.015）却区分度弱（AUC 0.608，不高于 Elo-only 0.615）；预注册价值可信度闸门三个设定全部 NO-GO；搜索、跨局资源规划、线性/整数规划、序列 PPO 与离策略评估均无稳健代理收益；"为后局留强英雄"的跨局资源价值被限定为有界负结果（β=+0.0064/SD，97.5% CI [−0.0063, +0.0186]，可排除 ≥1.86pp/SD）。机制互补"发明下一个组合"的探索在固定 133 英雄池、约 2,700 个未见组合与时间留出下 recall@5=0。大盘侧阵容价值 AUC 仅 0.5107 [0.4875, 0.5348]，79 个 KPL 强组合与 20 个强克制中 0 个可直接迁移。本文贡献在于：严格区分行为一致率与决策质量、给出可复现的负结果账本与预注册协议，并指出公开 BP 数据中的信息边界。所有一致率指标均不得解读为胜率提升。

### 1.3 Abstract draft (English)

This repository hosts two deliberately non-interchangeable research lines: KPL professional draft (9,857 games / 2,571 series, with step-level `bp_list` ground truth and BO7 fearless draft) and the peak/ranked mass-market pool. We evaluate a two-layer imitation/normative framework. On the imitation layer, a frozen selector (v29/v29np) reaches 50.15% Top-3 coach-agreement on the 2026-10 holdout (+2.30pp); in a purely out-of-sample full-BO7 blind comparison on 2026-11 finals (8 series / 44 games / 845 paired decisions) it beats a commercial black-box system by +12.1pp Top-3 (series-clustered bootstrap 95% CI [+9.88, +14.31]), but only +2.2pp Top-1. On the normative layer, the outcome simulator is well calibrated (ECE 0.015) but weakly discriminative (AUC 0.608, no better than Elo-only 0.615); all three settings of a pre-registered value-credibility gate return NO-GO; search, cross-game resource planning, integer programming, sequential PPO and off-policy evaluation show no robust proxy gain; cross-game resource value is resolved as a bounded negative result (β=+0.0064/SD, 97.5% CI [−0.0063, +0.0186], excluding effects ≥1.86pp/SD). Mechanistic complementarity fails to "invent" the next combination: recall@5=0 on a fixed 133-hero pool with roughly 2,700 unseen pairs under a temporal holdout. On the mass-market side, lineup value AUC is 0.5107 [0.4875, 0.5348] and none of 79 KPL strong combos or 20 strong counters transfers directly. The contributions are a strict separation of behaviour agreement from decision quality, a reproducible ledger of negative findings with pre-registered protocols, and a characterization of the information boundary of public draft data. No agreement metric should be read as a win-rate gain.

### 1.4 三类贡献 / Three contribution classes

| # | 贡献 / Contribution | 中文说明 | EN summary |
|---|---|---|---|
| C1 | 负结果账本与可复现协议 | 把有界负结果（跨局资源价值）、完全否证（未见组合 recall@5=0、组合/克制 0 迁移）、以及撤回记录（91m 泄漏、ban 侧 +5pp、Top-1 信息上限）作为一等结论；每项配预注册协议与停止规则。 | A ledger of bounded-negative, refuted, and retracted findings, each with a pre-registered protocol and stopping rule. |
| C2 | 方法学：尺子分离 | 明确"教练动作一致率"与"决策质量/胜率"是两种尺子；给出何时可以写成代理收益、何时必须写成"未观察到可用信号"的表述纪律。 | A methodological separation of imitation agreement from decision quality, with an explicit reporting discipline. |
| C3 | 瓶颈诊断与工程产物 | 证据一致指向可信价值评估与可观测信息（而非容量/算法）；同时交付完整 BP/BO7 规则引擎、冻结选择器与可复现脚本。 | A bottleneck diagnosis (credible valuation and observable information, not capacity) plus the rule engine, frozen selector, and reproduction scripts. |

### 1.5 目标读者与不宣称事项 / Audience and non-claims

中文：面向研究界（负结果方法学、游戏 AI 评估、离线决策评估）与工程界（规则引擎、评估尺子）。本文不宣称真实胜率提升、不宣称"优于教练"、不宣称价值函数已验证、不提供博彩建议；英雄/战队/选手名称与图标版权归腾讯及相关方所有。

EN: Audience: researchers (negative-result methodology, game-AI evaluation, offline decision evaluation) and practitioners (rule engines, evaluation protocols). The report claims no real win-rate improvement, no superiority over coaches, no validated value function, and gives no betting advice. Hero/team/player names and icons remain the property of Tencent and relevant rights holders.

---

## 2. 五个核心研究问题 / Five core research questions

| # | 中文问题 | English question | 主要判定 (先写死) | 对应章节 |
|---|---|---|---|---|
| RQ1 | 在严格 OOS 的完整 BO7 全局 BP 下，模仿教练的选择器是否仍领先可比基线？其优势落在 Top-1 还是 Top-3？ | Under strictly OOS full-BO7 fearless draft, does a coach-imitation selector still beat a comparable baseline, and does the gain sit in Top-1 or Top-3? | 模仿可测、可部署；优势主要在 Top-3 覆盖，Top-1 差距很小，且指标不是胜率。 | §4 |
| RQ2 | 历史 BP 数据能否支撑可信的"阵容 → 胜负"价值评估？ | Can historical draft data support a credible lineup-to-win value estimator? | 不能：校准好、区分度弱；预注册价值闸门 NO-GO；裁判目标与教练目标错配。 | §5 |
| RQ3 | 在弱价值或无可信价值上，搜索 / 跨局规划 / 数学规划 / RL / OPE 能否产生稳健收益？ | On weak or untrusted value, do search, cross-game planning, mathematical programming, RL, or OPE yield robust gains? | 均无稳健代理收益或明确为负；三条独立证据指向"瓶颈不在求解算法"。 | §6 |
| RQ4 | 公开 BP 数据的信息边界在哪里：哪些信号可学，哪些是标签一致性或噪声？ | What is the information boundary of public BP data: which signals are learnable, and which are label consistency or noise? | 只有队伍实力（Elo）稳定预测胜负；MoE/教练蒸馏/意图/软标签/容量/发明均否证或止于标签一致性。 | §7 |
| RQ5 | 跨赛事、跨生态（KPL → 大盘）、跨数据源的规律能否迁移，结论对切分与 seed 是否稳健？ | Do patterns transfer across tournaments, ecosystems (KPL → mass market), and data sources, and are conclusions robust to splits and seeds? | 静态迁移失败（0/79、0/20）；动态无传导；单 seed 正结果在双 seed 或 selector 复核中消失；大盘 meta 与职业 meta 近乎不相关。 | §8 |

---

## 3. 完整章节大纲 / Full chapter outline

> 每节给出：中文要点 / English key points、要回答的问题 / Question answered、主要证据 / Evidence、判定 / Verdict。

### §1 引言 / Introduction

- **要点**：提出"能学吗 → 该信吗"的范式转移；说明两条研究线数据/尺子/结论互不混用；预告负结果为主体。
- **Key points**: paradigm shift from learnability to credibility; two isolated research tracks; negative-result-first framing.
- **要回答的问题**：为什么一个"准确率不低"的 BP 助手仍不能回答"怎样赢"？
- **主要证据**：`README.md`（TL;DR、§1 研究范式、§9 边界）。
- **判定**：全文的论证边界在引言即声明。

### §2 任务、数据与规则 / Task, data, and rules

- **要点**：KPL 数据规模与逐手真值；全局 BP、Ban 数、顺序模板、BO7 第 7 局盲选、选边；大盘数据与三套 BP 顺序；大盘 meta 与职业 meta 的 Spearman 相关约 0（实验 6.5 为 0.008，n=64；README 第二部分另记 −0.007）。
- **Key points**: KPL data scale and ordered ground truth; fearless draft rules; BO7 blind decider; mass-market data and three ban schedules; near-zero meta correlation.
- **要回答的问题**：评估在什么规则与什么数据上进行？哪些口径不可混比？
- **主要证据**：`README.md` §5、`reports/experiment_results.md` §1、§6.5、§6.6。
- **判定**：口径先行；BO3 在部署时窗无样本、BO5 无行级预测，因此不填估计值。

### §3 尺子分离：一致率不是决策质量 / Metric separation: agreement is not quality

- **要点**：模仿轨目标是 P(教练选 h | 状态)，尺子是 Top-1/Top-3 + LOTO 赛事级配对 bootstrap；应然轨目标是 argmax P(胜 | 阵容 + h)，需要可信价值函数，当前无可用尺子。给出允许/禁止表述清单。
- **Key points**: imitation objective and expert agreement; normative objective requires a credible value function; allowed vs forbidden wording.
- **要回答的问题**：什么可以写成"代理目标收益"，什么只能写成"未观察到可用信号"？
- **主要证据**：`README.md` §0.3、§1、§4；`docs/selector_loto_protocol.md`；`docs/value_credibility_protocol.md`。
- **判定**：教练一致率不能当作策略优劣，全文所有数字按此口径标注。

### §4 模仿轨：可用性与边界 / The imitation track: capability and boundaries

- **要点**：v29/v29np 的构成；2026-10 留出 Top-3 50.15%（+2.30pp）；纯 OOS 完整 BO7 盲测 845 有效决策、Top-3 +12.1pp（CI 不跨 0）、Top-1 仅 +2.2pp；跨局后期 g2-7 +12.9pp；候选池口径不可直接横比；Top-1 信息上限被撤回（首手 LOO 下界 36.65% > selector ban Top-1 29.5%）。
- **Key points**: deployed selector; OOS full-BO7 blind test; Top-3 vs Top-1; candidate-pool incomparability; retracted information-ceiling claim.
- **要回答的问题**：RQ1 — 领先是否真实、是否只在覆盖层、是否可外推到未见系列赛？
- **主要证据**：`reports/selector_v29.md`、`reports/bo7_blind_oos.md`、`README.md` §0.2、表（§"当前最好模型"）、`reports/dev2_summary.md`。
- **判定**：模仿轨 **supported**（OOS 优势稳健），但优势限定在 Top-3 覆盖；不得写成胜率。

### §5 应然轨：价值可信度闸门 / The normative track: value-credibility gate

- **要点**：单局胜负模型 AUC 0.608 / Brier 0.240 / ECE 0.015，Elo-only 0.615，纯 Pick 0.486；系列赛 0.675 → 0.675 无增量；结构化价值与胜负 r=−0.0044 [−0.0118,+0.0021]；实验 A 三设定 NO-GO（g_hero −0.0026 / g_struct −0.2174 / g_meta −0.0061，188 局 / 56 大场）；裁判在真实阵容 AUC 0.809、在补全阵容仅 0.64–0.66，跟着裁判走无胜负增益证据（AUC 0.413 [0.215,0.610]）。
- **Key points**: calibrated but weak simulator; no series-level gain; NO-GO gate; judge/objective mismatch; judge loses discriminative power on rollouts.
- **要回答的问题**：RQ2 — 有没有可用的排序信号？裁判不可信还是目标错配？
- **主要证据**：`reports/experiment_results.md` §2–4、§17；`reports/value_credibility_a.md`；`docs/three_ablations_report.md`；`docs/search_credible_judge.md`。
- **判定**：**negative**（价值功能力不足）+ 诊断更新为"目标错配"；不接入动作生成。

### §6 弱价值上的搜索、规划与离线 RL / Search, planning, and offline RL on weak value

- **要点**：三消融搜索 Top-3 −1.77/−1.47pp；探索 B 中 V_AUDIT greedy 0.0563 > beam 0.0519 > PUCT 0.0509、权重扰动稳定率 27.2%；C 中 aware−greedy 代理分 +0.0085 [−0.0017,+0.0188] 跨 0；ILP 同池 −0.73pp [−4.37,+3.23]、全池 −10.10pp [−13.44,−6.77]；单局面 LP 松弛分数变量数 = 0（结构能解、系数不能）；序列 PPO 强 KL 几乎不动、弱 KL 一致率退化；OPE 轨迹 ESS 1.30/165（ban）、1.98/165（pick）；偏离 meta −0.074/SD [−0.114,−0.032]（泄漏修订后）。
- **Key points**: ablation losses; proxy gains with CIs crossing zero; ILP structure solvable but coefficients not; PPO negative; OPE ESS collapse; off-meta slightly negative.
- **要回答的问题**：RQ3 — 是算法不够还是目标不可信？
- **主要证据**：`docs/three_ablations_report.md`、`reports/search_b_protocol_results.md`、`reports/search_c_protocol_results.md`、`reports/ilp_baseline_results.md`、`docs/eval_ope_conclusion.md`、`reports/dev3_summary.md`、`README.md` §3。
- **判定**：**negative**（无稳健代理收益）；三条独立证据一致指向可信价值评估瓶颈。

### §7 信息边界与否证 / Information boundary and refutations

- **要点**：能力/关系/相位特征进 selector LOTO 8 赛事 + forward 6 折均不过、相位探针 16.97% ≈ 候选随机 17%；队伍/教练/风格 MoE 三种路由全输（−1.6~−5.1pp，16/16 超参），oracle +3~5pp 但门控 AUC 0.53~0.58；教练静态蒸馏 14 教练 0 正显著 / 4 负显著、均值 −2.7pp，LOTO 25 教练 0/25；软标签 L2 在 16/16 fold×phase 更差（ΔNLL +0.4826/+0.3910，ΔTop-3 −5.00/−10.15pp，经验 q 熵≈2.914、top 概率 0.143）；v41 B0 大模型 LOTO L>S 1/8、合并 −1.63pp [Bonferroni −3.06,−0.34]、forward 0/4 −3.28pp；对手意图 macro-F1 0.256 vs 常数 0.031（Δ +0.224 [0.214,0.235]）但属标签一致性、队伍历史零增量（test −0.0039 / val +0.0016）；机制互补未见组合 recall@5=0（固定 133 英雄池、约 2,700 候选、时间留出，KB TRAIN 698 → TEST 1338）。
- **Key points**: feature engineering failures; MoE gate unlearnable; no distillable coach; soft labels flatten an already dispersed target; capacity FAIL; intent predictability is label consistency; invention recall@5=0.
- **要回答的问题**：RQ4 — 公开数据里究竟有什么信号？否证是否稳健？
- **主要证据**：`README.md` §2.1、§2.2；`reports/soft_label_l2_conclusion.md`、`reports/draft_foundation_b0_conclusion.md`、`reports/dev6_opponent_intent.md`、`docs/invention_pilot.md`、`reports/style_moe_deep_dive.md`、`reports/coach_distill.md`。
- **判定**：**negative**（多项稳健否证）+ **open**（意图可预测但不可转化为策略优势）。把 recall@5=0 与容量 FAIL 作为核心贡献呈现，而非回避。

### §8 跨赛事、跨生态与稳健性 / Cross-tournament, cross-ecosystem, robustness

- **要点**：Group DRO 第一轮 R 协议 GroupBalance 最差段 +1.52pp [+0.65,+2.39]、5/5 双 seed，但 GroupDRO 双 seed 合并 CI 跨 0（单 seed 42 曾 +1.51pp）、CVaR −6.86pp；F 全新赛事 GroupBalance −0.11pp、GroupDRO +2.15pp [−0.07,+4.74] 跨 0；同一机制平移到部署 selector 后 R −0.08pp [−0.32,+0.06]、F −0.03pp [−0.15,+0.08] 均 no_evidence；训练赛 pick 增广 45.27% → 46.12%（+0.85pp，CI [−0.06,+1.80]，下界贴 0，未做多重比较校正），ban 侧 +5pp 为时间泄漏假象已作废、真实 player 特征严格 as-of 下无增益甚至有害；大盘 D1 阵容 AUC 0.5107 [0.4875,0.5348]、玩家实力 AUC 0.642；D3 79 组合/20 克制 0 可直接迁移、组合独立信号 Δ−0.0018 [−0.0078,+0.0040]；D10 ban 相邻日 ρ=0.8644 落在噪声带 [0.759,0.919]（静态常识）、无 KPL 传导（Δr −0.008 [−0.036,0.017]）；D13 冻结模型外窗 Top-1 9.04% vs 基线 5.81%（Δ +3.24pp [+0.0275,+0.0371]）、扩训 10.26%、窗内 10.49%，约 45–52 个不同下一英雄 / 3.6 nats 未解释；D14 教练克隆 Top-1 20.19% → 20.96%（+0.0078 [0.0010,0.0140]）、Top-3 38.89% → 39.81%（+0.0093 [0.0015,0.0176]），严格可见性下约 0.19；D20 前向外验证 Top-3 阶段策略 19.53%、分路 19.42%、KPL 组合迁移仅 6.74%（描述性、meta 陈旧 3–10 天）；D22 胜率信号仅巅峰千强分段 AUC 0.5704 [0.5437,0.5963]、去头部英雄后回落 0.489、置换对照 0.5132。
- **Key points**: fragile single-seed positive; failed replication on deployed architecture; exploratory scrim gain with CI touching zero; no mass-market lineup signal; zero direct transfer; static ban consensus; next-hand ceiling from missing player identity; coach cloning mildly positive; descriptive forward validation; bracket-specific win signal.
- **要回答的问题**：RQ5 — 结论能否迁移？哪些"正结果"经不起复核？
- **主要证据**：`reports/group_dro_conclusion.md`、`reports/selector_group_balance_conclusion.md`、`reports/v5_scrim_augmentation_report.md`、`reports/v5_scrim_ban_player_report.md`、`dapan_bp/findings/D1_summary.json`、`D3_ledger.json`、`D10_summary.json`、`D13_summary.json`、`D14_summary.json`、`D20_forward_validation.json`、`D22_signal_anatomy.json`。
- **判定**：以 **marginal / negative / open** 为主；不改部署。单 seed 正结果不得直接采信。

### §9 局限与边界声明 / Limitations and boundary statements

- **要点**：逐条列出第 5 节的七项边界声明（一致率≠质量、缺乏可信独立标签、单 seed/CI 跨 0、未做多重比较校正、负结果适用域、撤回记录、隐私合规）。
- **Key points**: the seven boundary statements of Section 5, in Chinese and English.
- **要回答的问题**：这篇报告能被怎样引用、不能被怎样引用？
- **主要证据**：`README.md` §0.3、§9；各结论报告的"边界/诚实声明"小节；预注册协议。
- **判定**：边界声明与正文同等重要，不得删减。

### §10 结论 / Conclusion

- **要点**：模仿轨可用且已部署；应然轨无正向证据；瓶颈是可信价值评估与信息边界；未来只走新信息源，不再试路由/架构变体；无可信价值时不上 MCTS/PUCT。
- **Key points**: imitation works; normative track has no positive evidence; pursue new information sources, not architecture variants.
- **要回答的问题**：五问各自最终答案是什么？(next steps)
- **主要证据**：`README.md` §9、`docs/FINAL_WRAPUP.md`、`reports/seven_gaps_review.md`。
- **判定**：总结不引入新数字。

### 附录 / Appendices

- A. 预注册协议索引（见 §6.3）。
- B. 可引用产物与复现命令（见 §6.4）。
- C. 数字口径对照表（同一指标不同口径不可混比：selector-only vs serve 全路径、10 月留出 vs 11 月 forward、候选池 Top-15 union vs 全合法池、决策级 CI vs 系列聚类 CI）。
- D. BibTeX 草稿（见 §7）。

---

## 4. 证据映射表 / Evidence mapping table

### 4.1 强度编码 / Strength codebook

| 标签 / Label | 含义 / Meaning |
|---|---|
| `supported` | 主张获得稳健正向证据（预注册判据通过、CI 不跨 0、多折或多 seed 一致）。 |
| `marginal` | 方向为正但未达稳健（CI 下界贴 0 或跨 0、单 seed、探索性、未做多重比较校正）。 |
| `negative` | 主张获得稳健负向证据（否证、明确负向、有界负结果、撤回后的结论）。"negative" 是证据强度标签，不是缺陷。 |
| `open` | 尚无定论（阳性只到标签/描述层、或 CI 跨 0 且效应量未排除、或未测）。 |

### 4.2 主表 / Main table

> 列 / Columns: Claim | Evidence (exact number) | Source file | Strength | Caveat

| Claim | Evidence (exact number) | Source file | Strength | Caveat |
|---|---|---|---|---|
| 数据规模：KPL 9,857 局 / 2,571 系列赛，2020-03-18 → 2026-10-27 | 9,857 局；2,571 系列；28 赛事；同队跨局重复 Pick 92/98,530 = 0.093% | `reports/experiment_results.md` §1；`README.md` §5.1 | supported | 逐手顺序真值来自 2,901 场 / 9,959 局 `bp_list`，与集合型 `prematch_games_raw.jsonl` 不可混用。 |
| BO7 盲测有效决策数 | 8 场 2026-11 BO7 系列 / 44 局 / 880 状态 / **845 个共同配对决策**；Wuce 35 手 `top=[]` 未配对 | `reports/bo7_blind_oos.md` §1–2 | supported | 未配对原因是黑盒接口缺候选，不是非法动作过滤；全量 880 与共同 845 只作敏感性描述。 |
| 模仿模型在纯 OOS 完整 BO7 上领先商业基线 | ours Top-3 **35.6%** vs 无策 D4.0 **23.6%**（+12.1pp）；系列聚类 bootstrap **+12.07pp, 95% CI [+9.88, +14.31]** | `reports/bo7_blind_oos.md` §2 | supported | 主 CI 为系列聚类；`bo7_blind_oos.json` 中 [+8.64, +15.62] 为旧 decision-level 口径，CI 过窄，不再作主 CI。指标是与教练动作一致率，非胜率。 |
| 优势主要在 Top-3 覆盖而非首位命中 | Top-1 16.3% vs 14.1%（**+2.2pp**）；Ban Top-3 +14.1pp；Pick Top-3 +10.0pp；g2-7 Top-3 +12.9pp | `reports/bo7_blind_oos.md` §2–3 | supported | 8 场系列赛样本有限；无策接口黑盒；候选池 Top-15 union 与研究全合法池不可直接横比。 |
| 模仿轨最佳离线一致率 | 2026-10 留出 Top-3 从 47.85% → **50.15%（+2.30pp）**；Ban 52.85% / Pick 47.45% | `reports/selector_v29.md` 行 3、30；`README.md` §0.2 | supported | 2026-10 留出；Pick 头 11 月 −1.05pp 方向相反，288 pick 决策标准误约 4pp。 |
| Top-1 信息上限说法已撤回 | 首局首手 LOO 下界 **36.65%** > selector ban Top-1 29.5%；首 Ban 可达区间 [22.5%, 43.5%] | `README.md` §2.1；`reports/dev2_summary.md` | negative | 原结论"Top-1 已贴信息上限"撤；Ban 段仍有 headroom。 |
| 单局胜负模拟器校准好但区分度弱 | AUC **0.608**、Brier **0.240**、ECE **0.015**；Elo-only AUC **0.615**；picks-only 0.486 | `reports/experiment_results.md` §2（完整 5-Ban 模拟器、测试集表） | negative | "校准好"不等于"可用裁判"；阵容概率跨度仅约 ±0.02，与集成标准差 0.032 同量级。 |
| 系列赛层阵容无增量 | Game 1 阵容 + Elo AUC **0.675**，与 Elo-only **0.675** 完全相同 | `reports/experiment_results.md` §4 | negative | 系列赛聚合降低噪声但阵容仍无增量。 |
| 价值与胜负几乎不相关 | 结构化价值 vs 胜负 **r = −0.0044 [−0.0118, +0.0021]** | `README.md` §0.2；`docs/three_ablations_report.md` | negative | 代理价值不是胜负价值。 |
| 价值可信度闸门 NO-GO | 188 局 / 56 大场；g_hero **−0.0026**、g_struct **−0.2174**、g_meta **−0.0061** | `README.md` §3；`reports/value_credibility_a.md` | negative | 预注册三门槛（ΔR²>0.02、CI>0、shuffle 对照）全部不过；探索性 B/C 仅在协议覆盖条款下开展。 |
| 裁判目标与教练目标错配（而非单纯"不可信"） | 裁判在真实阵容 AUC **0.809**、任意补全阵容仅 **0.64–0.66**；跟裁判走大场 AUC **0.413 [0.215, 0.610]**；教练动作 Top-1 从 base 49.3% 降到 win 重排 21.9% | `reports/experiment_results.md` §17；`docs/search_credible_judge.md` | negative | 裁判是短时程群体胜率动量，教练还优化构成/体系/跨局资源。 |
| 搜索在弱价值上无稳健收益 | 三消融 Top-3 **−1.77 / −1.47pp**；B 中 V_AUDIT greedy **0.0563** > beam 0.0519 > PUCT 0.0509、权重扰动稳定率 **27.2%**；C 中 aware−greedy **+0.0085 [−0.0017, +0.0188]** 跨 0 | `README.md` §3 表；`reports/search_b_protocol_results.md`、`reports/search_c_protocol_results.md` | negative | 代理分不是胜率；机制可跑但收益不可信。 |
| 线性/整数规划：结构可解、系数不可用 | 单局面 LP 松弛分数变量数 **= 0**；440 个 OOS pick 决策上同池 ILP vs selector Top-3 **−0.73pp [−4.37, +3.23]**、全池 **−10.10pp [−13.44, −6.77]** | `README.md` §3；`reports/ilp_baseline_results.md` | negative | 同池不可行率 39.1%；配合/克制二次项线性化后已是 MILP，且实测交互项≈0。 |
| 序列 PPO 无正向证据 | 强 KL=1.0/30 updates：纯序列 33.66% → PPO+序列 36.51% 但覆盖≈0.80；弱 KL=0.1/60 updates：31.28% → 34.31% | `reports/experiment_results.md` §7.13 | negative | 强 KL 几乎不动，弱 KL 一致率退化；弱裁判/价值奖励不足以支撑 PPO。 |
| OPE 不可行 | 轨迹级 IPS ESS **1.30/165（ban）**、**1.98/165（pick）**；DR 无可靠 reward model | `README.md` §2.1；`docs/eval_ope_conclusion.md` | negative | 单步 IPS 概念错误；ESS 崩溃使方差不可控。 |
| 偏离 meta 的"探索收益"略为负 | 全样本外部先验 **−0.074/SD [−0.114, −0.032]**（泄漏修订后） | `README.md` §2.1；`reports/dev3_summary.md` | negative | 上下文 surprisal 不显著；原 +3.03 英雄质量系数因 91m 泄漏撤回。 |
| 91m 日胜率作为 as-of 先验已撤回（泄漏） | lag 0 AUC **0.808** → lag 1 **0.497**；赛事日胜率曾显示 AUC 0.79 | `README.md` §2.1、§5.1；`reports/leak_audit.md`、`reports/win_signal_decomposition.md` | negative | 标注日期 d 的快照含当日赛果；presence 口径未受污染。 |
| 公开数据里唯一稳定胜负信号是队伍实力 | 时间切分 test AUC：基线 **0.596** → 加英雄质量 **0.605**；分工/顺序/对手偏好/ban 价值均不涨；ban 价值系数 −0.182 不显著 | `README.md` §0.2；`reports/win_signal_decomposition.md` | supported | 信号极弱；不能外推为"阵容质量可评估"。 |
| 跨局资源价值为有界负结果（核心贡献） | 2,396 系列 / 7,289 局；presence β=**+0.0064/SD**、97.5% CI **[−0.0063, +0.0186]**、wild p=0.374、安慰剂 p=0.250/0.357；方差缩减规格上界 0.0187 未收紧；可排除 **≥1.86pp/SD**，80% power MDE≈3pp | `reports/dev5_resource_value.md` §2–4；`docs/dev5_resource_value_prereg.md` | negative | 不得写成"证明零效应"；小于该界无分辨力；强度口径是归档 90 天热度/胜率，不等于教练主观估值。 |
| 早期 +0.0308/SD 资源价值与 ban 侧 +5pp 均已作废 | +0.0308 来自 91m 快照回写；scrim ban +5pp 来自按局随机切分 + 全量 player pool 的时间泄漏 | `reports/dev1_summary.md`、`reports/leak_audit.md`、`reports/v5_scrim_ban_player_report.md` §"错误与纠正" | negative | 修正后 KPL 严格 OOS 真实 player 特征对 ban 无增益（Top-1 Δ−0.0061 [−0.0128,+0.0006]）；训练赛严格时点显著为负（Δ−0.0455 [−0.0795,−0.0114]）。 |
| 对手意图标签可预测，但不是教练读心 | test macro-F1 **0.256** vs 常数 **0.031**（Δ **+0.224 [0.214, 0.235]**）；balanced acc 0.306；队伍历史零增量（test **−0.0039** / val **+0.0016**，符号相反） | `reports/dev6_opponent_intent.md` §2–4 | open | 标签是可见状态 + 动作的函数，State 特征与 labeler 同源 → 标签一致性；既有辅助 loss（pick −0.91pp）与候选特征（+0.30pp [−0.55,+1.15]）均无动作增益。 |
| MoE 路由与教练蒸馏均无收益 | 队伍/教练/风格三路由全输全局（**−1.6~−5.1pp**，16/16 超参组）；oracle **+3~5pp** 但门控 AUC **0.53~0.58**；14 教练 0 正显著 / 4 负显著、均值 **−2.7pp**，LOTO 25 教练 **0/25**；可蒸馏性跨时相关 **0.236** | `README.md` §0.2；`reports/style_moe_deep_dive.md`、`reports/coach_distill.md` | negative | oracle 上界不可作为可实现精度；"各教练 TOP"仅作可解释性/数据质量诊断。 |
| 软标签/分布匹配路线 FAIL（L2） | 1-seed 250-step，LOTO 8 赛事，soft 在 **16/16 fold×phase** 更差；ΔNLL ban **+0.4826 [+0.4060,+0.5639]**、pick **+0.3910 [+0.2034,+0.5665]**；ΔTop-3 **−5.00pp / −10.15pp**；经验 q 熵≈**2.914**、top 概率 **0.143** | `reports/soft_label_l2_conclusion.md` §1–3 | negative | 负向差距远超 seed 噪声；按预注册 §6 关闭软标签路线，不进入 L3。尺子仍是一致率，不解释胜率。 |
| 更大模型路线 FAIL（v41 B0） | 250-step / 1-seed；LOTO L>S **1/8**（ban 与 pick 各 1/8），合并 **−1.63pp [Bonferroni −3.06, −0.34]**；forward 4 折 **0/4**、**−3.28pp [−3.51, −3.02]** | `reports/draft_foundation_b0_conclusion.md` §1–2 | negative | 6-step 冒烟的正向是欠拟合差异，全预算反转；按规则关闭更大模型/LoRA/蒸馏搜索。 |
| 未见组合的"发明"信号为零（核心贡献） | 固定 **133 英雄池**、约 **2,700** 未见组合、时间留出：人气基线 / 规则 KB / LLM affordance / hybrid 的 **recall@5 全为 0**；规则 KB mean_rank 1087 vs 人气 675；机制分 KB TRAIN **698** → TEST **1338** | `docs/invention_pilot.md` §6；`README.md` §2.1、§2.3 | negative | 早期 "#2/66" 是 pilot 池从事件英雄挑选造成的选择偏差；严格标签（lift≥5、≥10 局）仅 2 个事件。 |
| Group DRO 第一轮：有限正向且不稳健 | R 双 seed GroupBalance 最差段 **+1.52pp [+0.65,+2.39]、5/5**；GroupDRO **+0.92pp [−0.03,+1.72]、4/5**（单 seed42 曾 +1.51pp [+0.09,+3.33]，seed43 仅 +0.32pp）；CVaR **−6.86pp**；F 全新赛事 GroupBalance **−0.11pp**、GroupDRO **+2.15pp [−0.07,+4.74]** | `reports/group_dro_conclusion.md` §1、§3–5 | marginal | GroupBalance 红利来自给小赛事更多权重；F 中测试赛事不在训练集，红利消失；R/F 为教练一致率，非胜率。 |
| 同一机制在部署 selector 上未复现 | R worst-group **−0.08pp [−0.32,+0.06]、3/5**；F overall **−0.03pp [−0.15,+0.08]、3/6**；均 `no_evidence` | `reports/selector_group_balance_conclusion.md` §2–4 | negative | CI 上界约 +0.06pp / +0.08pp，只能说明部署预算下无可检出的 ≥0.1pp 级增益；不改部署。 |
| 训练赛 pick 增广为边缘正向（不部署） | 82 局训练赛 pick 并入；pick Top-3 **45.27% → 46.12%（+0.85pp, CI [−0.06,+1.80]）**；Top-1 **22.97%→23.09%（+0.12pp, CI [−0.57,+0.83]）** | `reports/v5_scrim_augmentation_report.md` §结果、局限 | marginal | CI 下界压在 0；开发性对照、非预注册正式实验、**未做多重比较校正**；val/test 仍纯 KPL。 |
| 大盘阵容价值无信号 | 阵容价值 AUC **0.5107 [0.4875, 0.5348]**；玩家个人实力 AUC **0.642 [0.620, 0.665]** | `dapan_bp/findings/D1_summary.json` headline | negative | 大盘 meta 与职业 meta 近乎不相关（Pick Spearman 0.008, n=64；README 第二部分另记 −0.007），价值模型不能搬 KPL 参数。 |
| KPL 组合/克制向大盘静态迁移为零 | **79 个强组合 0 个可直接迁移**（42 需条件、37 不可迁移）；**20 个强克制 0 个可直接迁移**（6 需条件、14 不可迁移）；方向一致率 KPL vs 91m **3/11=27%**、KPL vs 大盘 **3/13=23%**；holdout"可直接迁移"组后半胜率均值 **0.476** | `dapan_bp/findings/D3_ledger.json` FINDING-D3-05；`D3_counters.json`、`D3_combo_signal.json` | negative | 组合独立信号 Δ−0.0018 [−0.0078,+0.0040]；KPL 域 pair 增益 −0.0199 [−0.0240,−0.0159] 显著为负。 |
| 大盘 ban 是静态常识而非共识形成过程 | 相邻日 ρ 中位数 **0.8644**，噪声 95% 带 **[0.759, 0.919]**，观测百分位 **0.517**；ban 与热度 ρ=**0.861**；KPL→大盘传导 Δr **−0.008 [−0.036, 0.017]** | `dapan_bp/findings/D10_summary.json` key_numbers | negative | 抓取爬坡造成首末窗口混淆；KPL 数据止于 2026-10-27，重叠仅 24 局 / 4 天，lag 0–14 不可检验。 |
| 下一手预测外窗下降主要来自训练量与 meta 漂移 | 冻结模型外窗 Top-1 **9.04% [0.0856, 0.0953]** vs 基线 **5.81%**（Δ **+3.24pp [+0.0275,+0.0371]**）；扩训 **10.26%**、窗内 **10.49%**；同状态仍有约 **45–52** 个不同下一英雄、**≈3.6 nats** 未解释 | `dapan_bp/findings/D13_summary.json` headline、decomposition | negative | 玩家池 oracle **≈54–57%**、角色 oracle **≈19%**：缺失信息是执行者英雄池，而 94.89% 对局共用一个抓取 hash，无法归因。 |
| 教练风格克隆略正但保守估计仍约 0.19 | Top-1 **20.19% → 20.96%**（Δ **+0.00777 [0.00101, 0.01402]**）；Top-3 **38.89% → 39.81%**（Δ **+0.00929 [0.00154, 0.01758]**）；严格可见性下约 **0.19**；约 **70%** 错误无法由公开 BP 特征解释 | `dapan_bp/findings/D14_summary.json` headline、error_decomposition | marginal | n=5,920；ranker 优势是时间特定的、温和的（LOMO 8/10 月为正，仅 2 月 CI 排除 0）。 |
| 前向外验证只支持阶段/分路策略，KPL 组合迁移最差 | Top-3：阶段 **19.53%**、分路 **19.42%**、热度 14.81%、**KPL 组合仅 6.74%**；v3−热度配对 Δ **+4.72pp [+0.0427,+0.0513]** | `dapan_bp/findings/D20_forward_validation.json` A_forward_agreement | marginal | 1,350 局 / 13,500 决策；日榜止于 11-09、测试 11-12..11-19，meta 陈旧 3–10 天；描述性、不宣称胜率。 |
| 胜率信号只在巅峰千强分段且依赖头部英雄 | 巅峰千强 raw AUC **0.5704 [0.5437, 0.5963]**，去 top5 后 **0.489 [0.4649, 0.514]**；顶端排位 0.4908、全分段 0.4685、赛事 0.4963；置换对照 **0.5132** | `dapan_bp/findings/D22_signal_anatomy.json` A_win_signal | marginal | 探索性、离线、无随机化；执行行缺 pick 顺序；不可宣称胜率收益。 |
| 时间外/赛事切分下"旧数据拖累"是英雄级正面发现 | 英雄 Top-1 全历史 **0.095 → 近期 0.136（+4.1pp）**；完整 selector 全历史 vs 部署短窗口 pick Top-3 **−2.85pp [−4.12,−1.58]**、ban Top-3 **−3.52pp [−4.91,−2.12]** | `README.md` §0.2、§2.2；`reports/league_cutoff.md`、`reports/selector_window_ablation.md` | supported | 分工级无稳定拖累；教练专家切近期更差。指标为教练一致率。 |

---

## 5. 结论边界声明 / Boundary statements

> 中英逐条对应；写作时不得删减或弱化。 / Each statement is given in both languages; none may be weakened in the final report.

**BS1 — 教练一致率不是策略优劣。**
中文：Top-1/Top-3 衡量"像不像教练"，不是"能不能赢"。纯 OOS BO7 的 +12.1pp 是 Top-3 覆盖优势，Top-1 仅 +2.2pp；没有任何结果验证的评估器支持"胜率提升"或"优于教练"的表述。
EN: Top-1/Top-3 measure imitation of coaches, not winning. The +12.1pp OOS gain is a Top-3 coverage effect; Top-1 is only +2.2pp. No outcome-validated evaluator supports claims of win-rate improvement or superiority over coaches.

**BS2 — 价值评估缺乏可信独立标签。**
中文：模拟器校准好（ECE 0.015）但区分度弱（AUC 0.608 ≤ Elo-only 0.615）；结构化价值与胜负 r=−0.0044；价值闸门 NO-GO；裁判在真实阵容与补全阵容上 AUC 差距大（0.809 vs 0.64–0.66）。因此"阵容价值""代理分"不得改称"胜率价值"。
EN: The simulator is calibrated (ECE 0.015) but weakly discriminative (AUC 0.608, not above Elo-only 0.615); structured value correlates with wins at r=−0.0044; the value gate is NO-GO; the judge's AUC drops from 0.809 on real lineups to 0.64–0.66 on rollouts. "Lineup value" and "proxy score" must not be relabelled as "win value".

**BS3 — 单 seed 与 CI 跨 0 的结果不得升格。**
中文：GroupDRO 单 seed 42 的 +1.51pp 在双 seed 复核后 CI 跨 0；训练赛增广 +0.85pp 的 CI 下界为 −0.0006；v41 B0 与 L2 均为 1-seed 初筛（但因方向一致、CI 远离 0 而判 FAIL）；探索性 B/C 的 C 臂 CI 跨 0。按项目纪律，CI 下界 > 0 才算稳健。
EN: GroupDRO's single-seed +1.51pp loses significance after dual-seed replication; the scrim augmentation +0.85pp has a CI lower bound of −0.0006; v41 B0 and L2 were single-seed screens (FAIL was decided because effects were far from zero); exploratory arm C's CI crosses zero. By the project gate, a CI lower bound above zero is required for robustness.

**BS4 — 未做多重比较校正。**
中文：训练赛增广报告明确写明"开发性对照，非预注册正式实验，未做多重比较校正"；Group DRO 报告写明组标签只按赛事、版本×赛制交叉组未纳入以避免多重比较；稳健目标与规则变体搜索报告同样标注"多重比较未校正，不能择优宣称有效"。因此探索性搜索中出现的最好臂只能记为探索性。
EN: The scrim report explicitly states "developmental comparison, not a pre-registered formal experiment, no multiple-comparison correction"; the Group DRO report excludes version × format crossing groups to avoid multiple comparisons; robust-objective and rule-variant reports likewise note uncorrected multiplicity. The best arm of an exploratory search cannot be claimed as validated.

**BS5 — 负结果的适用域。**
中文：dev5 的"有界负结果"是本设计与本数据的边界（可排除 ≥1.86pp/SD，小于该界无分辨力），不是"证明零效应"，也不是对所有规则/所有赛季的普适定理；recall@5=0 限于固定 133 英雄池 + 时间留出 + 这套标签；0/79、0/20 限于这套迁移判别规则与这批 holdout 数据。
EN: dev5's bounded negative result is a boundary of this design and data (excluding ≥1.86pp/SD, no resolution below it), not a proof of zero effect nor a universal theorem; recall@5=0 is limited to the fixed 133-hero pool, temporal holdout, and this label set; 0/79 and 0/20 are limited to these transfer rules and this holdout.

**BS6 — 撤回与更正记录必须保留。**
中文：91m 日胜率作 as-of 先验（lag 0 AUC 0.808 → lag 1 0.497）、dev1 的 +0.0308/SD、dev3 的 +3.03、scrim ban 的 +5pp、"Top-1 已贴信息上限"、机制互补早期 "#2/66" 均已撤回或更正。任何引用旧数字的地方必须同时引用撤回说明。
EN: The following have been retracted or corrected: 91m daily win rate as as-of prior (lag 0 AUC 0.808 → lag 1 0.497), dev1's +0.0308/SD, dev3's +3.03, scrim ban's +5pp, the "Top-1 at information ceiling" claim, and the early "#2/66" mechanism-complementarity result. Any citation of an old number must cite the retraction alongside it.

**BS7 — 开源隐私与数据合规。**
中文：个人对战记录不进入本仓库；巅峰赛 2100–2500 分 BP 记录保存在需授权访问的私有存储，仓库只引用聚合结论；外部 KPL 数据以只读方式引用，本地存放路径因环境而异、不写入仓库；凭证（`.secrets/` 及任何含 auth/token/secret 的路径）被明确排除。本文不提供任何本地绝对路径。
EN: Personal battle records never enter this repository; peak-tier 2100–2500 BP records live in an access-controlled private store and only aggregate findings are cited; external KPL data is referenced read-only with environment-specific paths never committed; credentials (`.secrets/` and any auth/token/secret path) are explicitly excluded. This document contains no local absolute paths.

---

## 6. 参考文献与可引用产物 / References and citable artifacts

### 6.1 核心报告 / Core reports

- `README.md` — 总览、结论速查表、证据账本、表述边界、第二部分大盘研究。
- `reports/experiment_results.md` — 数据审计、胜负模型、模拟器、RL、版本演进、dev5/dev6/B0 等结论。
- `reports/bo7_blind_oos.md` — 纯 OOS 完整 BO7 盲测（845 决策、系列聚类 CI）。
- `reports/selector_v29.md` — 冻结选择器 v29 的 Top-3 50.15%（+2.30pp）。
- `reports/value_credibility_a.md`、`docs/three_ablations_report.md` — 价值闸门与三消融。
- `reports/search_b_protocol_results.md`、`reports/search_c_protocol_results.md` — 探索性搜索 B/C。
- `reports/ilp_baseline_results.md`、`docs/ilp_baseline_protocol.md` — ILP 基线。
- `docs/eval_ope_conclusion.md`、`reports/dev3_summary.md` — OPE 与偏离 meta。
- `reports/win_signal_decomposition.md`、`reports/leak_audit.md` — 胜负信号分解与 91m 泄漏。
- `reports/dev5_resource_value.md`、`reports/dev6_opponent_intent.md` — 资源价值有界负、意图标签一致性。
- `reports/soft_label_l2_conclusion.md`、`reports/draft_foundation_b0_conclusion.md` — L2 FAIL、B0 FAIL。
- `reports/group_dro_conclusion.md`、`reports/selector_group_balance_conclusion.md` — 跨赛事鲁棒性两轮。
- `reports/v5_scrim_augmentation_report.md`、`reports/v5_scrim_ban_player_report.md` — 训练赛增广与 ban/player 修正。
- `docs/invention_pilot.md` — 未见组合 recall@5=0。
- `reports/style_moe_deep_dive.md`、`reports/coach_distill.md`、`reports/team_strength_overall.md` — MoE、蒸馏、强/弱队。
- `docs/FINAL_WRAPUP.md`、`reports/seven_gaps_review.md` — 七项证据缺口复核与交接。

### 6.2 大盘 findings（JSON，数字同源）/ Dapan findings

`dapan_bp/findings/D1_summary.json`（阵容 AUC 0.5107 / 实力 0.642）、`D3_ledger.json`（0/79、0/20）、`D3_combo_signal.json`（Δ−0.0018）、`D10_summary.json`（ban 静态）、`D11_summary.json`（抓取偏差撤回）、`D12_final_stats.json`（无时间传导）、`D13_summary.json`（外窗 9.04% / 10.26%）、`D14_summary.json`（教练克隆 20.96%/39.81%）、`D20_forward_validation.json`（前向外验证）、`D22_signal_anatomy.json`（分段胜率信号）。聚合入口：`dapan_bp/findings/LEDGER.md`、`dapan_bp/reports/SYNTHESIS_PHASE1.md`。

### 6.3 预注册协议 / Pre-registration protocols

`docs/value_credibility_protocol.md`（实验 A）、`docs/search_experiments_protocol.md`（B/C）、`docs/selector_loto_protocol.md`（LOTO 尺子）、`docs/three_ablations_report.md`、`docs/ilp_baseline_protocol.md`、`docs/dev5_resource_value_prereg.md`、`docs/dev6_opponent_intent_prereg.md`、`docs/agent_l2_soft_labels.md`（L2）、`docs/agent_v41_draft_foundation.md`（B0）、`docs/group_dro_protocol.md`、`docs/selector_group_balance_protocol.md`、`docs/decay_patch_window_protocol.md`、`docs/selector_forward_oos_protocol.md`、`docs/judge_as_ruler_protocol.md`。

### 6.4 代码与可复现产物 / Code and reproduction artifacts

- 规则与状态机：`src/kplbp/env/draft.py`、`series.py`、`blind.py`、`simulator.py`、`series_value.py`。
- 策略与选择器：`src/kplbp/rl/`、`src/kplbp/search/proxy_value.py`。
- 实验脚本：`scripts/experiment_three_ablations.py`、`experiment_search_b.py`、`experiment_search_c.py`、`experiment_value_credibility.py`、`dev5_resource_value_power.py`、`dev6_opponent_intent.py`、`experiment_group_dro.py`、`experiment_selector_group_balance.py`、`invention/`。
- 数据与检查点：`data/processed/games.parquet`、`series.parquet`、`heroes.parquet`；`dapan_bp/data/processed/games.parquet`；冻结 checkpoint 位于 `runs/`。
- 图与复现脚本：`docs/figures/`、`scripts/build_readme_data_figures.py`、`scripts/build_research_figures.py`、`scripts/build_dapan_figures.py`。
- 复现命令见 `README.md` §7 与各报告的"复现"小节；测试命令 `python -m pytest -q`（66 passed）。

---

## 7. BibTeX 草稿 / BibTeX draft

```bibtex
@misc{beyond_imitation_2026,
  title  = {Beyond Imitation: Evaluating the Limits of Draft Intelligence in Honor of Kings / 超越模仿：王者荣耀 BP 智能体的决策能力与信息边界研究},
  author = {{draft-atlas contributors}},
  year   = {2026},
  howpublished = {Technical report outline},
  url    = {https://github.com/hccccc01333/draft-atlas},
  note   = {Outline and evidence map; all numbers sourced from repository reports and findings}
}

@software{draft_atlas_repo,
  title  = {draft-atlas: Honor of Kings Ban/Pick Research Atlas},
  author = {{draft-atlas contributors}},
  year   = {2026},
  url    = {https://github.com/hccccc01333/draft-atlas},
  license = {MIT}
}

@techreport{bo7_blind_oos_2026,
  title  = {Pure Out-of-Sample Full-BO7 Global Ban/Pick Blind Comparison: v29np vs Wuce D4.0},
  author = {{draft-atlas contributors}},
  year   = {2026},
  institution = {draft-atlas},
  url    = {https://github.com/hccccc01333/draft-atlas},
  note   = {845 paired decisions; series-clustered bootstrap CI [+9.88, +14.31]}
}

@techreport{dev5_resource_value_2026,
  title  = {Cross-Game Resource Value: A High-Power Replication with a Bounded Negative Result},
  author = {{draft-atlas contributors}},
  year   = {2026},
  institution = {draft-atlas},
  url    = {https://github.com/hccccc01333/draft-atlas},
  note   = {beta = +0.0064/SD, 97.5\% CI [-0.0063, +0.0186]; excludes effects >= 1.86pp/SD}
}

@techreport{invention_pilot_2026,
  title  = {Can Mechanistic Complementarity Anticipate Undiscovered Combos? A Negative Result},
  author = {{draft-atlas contributors}},
  year   = {2026},
  institution = {draft-atlas},
  url    = {https://github.com/hccccc01333/draft-atlas},
  note   = {Fixed 133-hero pool, ~2700 unseen pairs, temporal holdout, recall@5 = 0}
}

@techreport{soft_label_l2_2026,
  title  = {L2 Soft-Label Selector: Pre-Registered FAIL and Stop Rule},
  author = {{draft-atlas contributors}},
  year   = {2026},
  institution = {draft-atlas},
  url    = {https://github.com/hccccc01333/draft-atlas},
  note   = {16/16 fold-by-phase worse; Delta Top-3 -5.00pp / -10.15pp}
}

@techreport{draft_foundation_b0_2026,
  title  = {Capacity Gate B0: Larger Models Are Significantly Worse at Coach Imitation},
  author = {{draft-atlas contributors}},
  year   = {2026},
  institution = {draft-atlas},
  url    = {https://github.com/hccccc01333/draft-atlas},
  note   = {LOTO L>S 1/8; pooled Delta -1.63pp, Bonferroni CI [-3.06, -0.34]; forward 0/4}
}

@techreport{group_dro_2026,
  title  = {Cross-Tournament Distributionally Robust Draft Decision Learning: Limited Positive Then Failed Replication},
  author = {{draft-atlas contributors}},
  year   = {2026},
  institution = {draft-atlas},
  url    = {https://github.com/hccccc01333/draft-atlas}
}

@techreport{dapan_lineup_2026,
  title  = {Mass-Market Draft Lineup Value Has No Outcome Signal: AUC 0.5107},
  author = {{draft-atlas contributors}},
  year   = {2026},
  institution = {draft-atlas},
  url    = {https://github.com/hccccc01333/draft-atlas},
  note   = {Based on dapan_bp/findings/D1_summary.json; skill advantage AUC 0.642}
}
```

> 引用注意 / Citation note：若引用早期数字（+0.0308/SD、+3.03、ban +5pp、"#2/66"、AUC 0.79、Top-1 信息上限），必须同时引用 BS6 所列撤回说明。
> When citing any earlier number (+0.0308/SD, +3.03, ban +5pp, "#2/66", AUC 0.79, Top-1 information ceiling), cite the corresponding retraction in BS6 alongside it.
