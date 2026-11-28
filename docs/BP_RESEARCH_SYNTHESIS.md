# KPL BP 研究综述：按六层提纲盘点证据与开放问题

> 2026-11-21。本文是**研究备忘**，不是工程交付。所有结论来自本仓库已有的预注册实验与机器报告；
> 数字均可追溯到下列路径。本文不产生新的实验结果，也不把代理指标写成胜率。
>
> 六层提纲：①结构化知识 ②局面价值 ③对手策略 ④博弈搜索 ⑤系列赛决策 ⑥解释与回测。

---

## 0. 一句话结论

按六层提纲盘点后，格局很清晰：**"描述教练怎么选"（层①③⑤⑥的行为侧）有可复现的正结论；
"应该选什么"（层②④⑤的应然侧）在当前数据下不可识别，并且已被多轮预注册实验反复否定。**
统一解释不是模型不够大或搜索不够深，而是**信息与标签不足**：没有可信价值尺子、没有对手标签、
教练动作是重建的、版本漂移剧烈。所有"升级价值输入让搜索翻身"的路线已在 2026-11 关闭。

判定必须分三层（`docs/algorithm_panorama_report.md` §1）：
- **A 一致率**：与教练实际动作的一致程度——本文所有数字都属于这一层；
- **B 决策质量**：某动作"更好"——无可信价值模型，不可测；
- **C 实战胜率**——无在线/OPE（IPS ESS 1–2/165），不可测。

---

## 1. 逐层盘点

### ① 结构化知识层 — 有资产、无因果

**Established**
- 官网关系 KB：134 英雄 × 6 条 = **804** 条边 + 134 条能力条；与营地实测克制/搭配指数互补，不合并（`docs/official_hero_relations.md`）。PR1 审计：804 条忠实、方向错 0、统计字段全 null 不造假（`reports/pr1_review/verdict.md` §5）。
- 巅峰赛大盘：**25,158** 对组合的分位置 counter/synergy 胜率表（`reports/counter_synergy_report.md`）。
- 组合反事实标签：27,866 行 / 864 局 / 352 对，中位场次 3,409（`reports/combo_counterfactual_report.md`）。
- 强绑定 pair 可复现：孙尚香+太乙真人 lift 11.0，test 观察 0.509 vs meta 0.063（8 倍，n=2,297）（`docs/opponent_belief.md`）。

**Closed（负结果）**
- Gate A FAIL：A1 r=+0.0057 CI [−0.0839,+0.0288]；A3 覆盖 0.359 < 0.80（`reports/combo_counterfactual_signal.md`）。
- Gate B FAIL：入 selector 后 ΔNLL=+0.0564 CI [+0.0220,+0.1418]（变差）（`reports/gate_b_combo.md`）。
- 官网关系入 selector：ban −0.06pp [−0.97,+0.91]、pick +0.61pp [−0.06,+1.27]，均不显著（`reports/selector_v37_official_relations.md`）；dev7 机制标签同样不显著。
- **知识撑不起 CoT**：专家选择的关系得分 0.0269 vs 随机 0.0194，差 +0.0075 [0.0027,0.0124]——显著但每 100 决策只多 0.75 个有利关系；KB 密度仅 804/134²≈4.5%，约 89% 官方对在实测矩阵取 0（`reports/llm_bp_final_verdict.md` 追加诊断）。用它生成的"理由"是编造的因果故事。
- "预测下一个被发明的组合"：固定全池 + 时间留出下 recall@5=0，机制互补无发明信号。

**Open**：关系知识要能解释专家选择，必须先扩充并验证；否则只能作描述性卡片，不能作训练监督或理由来源。

### ② 局面价值模型 — 已证伪的应然轨道

**Closed（决定性证据）**
- 结构化价值 `MV=0.35SYN+0.35CTR+0.30GAP` 与真实胜负**零相关**：pick margin 与获胜 r=**−0.0044** [−0.0118,+0.0021]；高/低价值组胜率 50.21%/50.09%（`docs/three_ablations_report.md` §4，`reports/decision_quality.json`）。
- 价值可信度实验 A **NO-GO**（188 局/56 大场）：g_hero ΔR²=−0.0026、g_struct=−0.2174、g_meta=−0.0061，三设定全 FAIL（`reports/value_credibility_a.md`）。gate 标准见 `docs/value_credibility_protocol.md` §4：ΔR²>0.02、partial_r>0.15、cluster CI 下界>0、shuffle 检验、fold_sign≥4/5。
- 胜负模拟器校准好但区分度弱：AUC 0.608 ≈ Elo-only 0.615、ECE 0.015（`reports/win_signal_decomposition.md`）；不能当裁判。
- 跨局资源价值 dev5 有界负：presence β=+0.0064 [−0.0063,+0.0186]；旧 +0.0308/SD 因 91m 快照泄漏已撤回（`reports/dev5_resource_value.md`、`reports/leak_audit.md`）。
- BTL：β 作为**独立先验**有效（Top-1 0.132 高于冠军 0.118），但作为 ILP/搜索系数显著更差（`reports/bench_btl/CONCLUSION.md`）。胜负学到的强度可用于先验，不可用于优化目标。

**Open（唯一正当形态）**：先拿到经结果验证的评估器，再谈价值。当前 p8 只是代理收益标签。

### ③ 对手策略模型 — 有信号，无标签

**Established**
- DRON-lite 优于静态 meta：ΔTop-3 **+3.14pp** [+1.80,+4.66]、ΔNLL −0.386——首个独立正信号，但仍弱于冠军（`reports/bench_p3/CONCLUSION.md`）。
- 序列 GRU 优于 DRON：ΔTop-3 **+3.39pp** [+1.46,+5.23]，vs meta +6.13pp——BP 时序结构携带超出队伍风格聚类的信息（`reports/bench_seq_opponent/CONCLUSION.md`）。
- 真实 forward OOS 复制了 DRON 正信号（+2.75pp Top-3、−0.365 NLL）（`docs/algorithm_panorama_report.md` §4.8）。

**Closed**
- **对手类型不可辨识**：教练指纹 Jaccard 0.12、门控 AUC 0.53–0.58，加特征反降；硬路由 MoE −1.6~−5.1pp，16/16 超参一致（`reports/research_conclusions_202611.md` §3）。S7 全量复验：队伍条件频率**复现不出** DRON 排序增益（Top-3 Δ+0.12pp CI 跨 0）。
- S9 **不是对手策略模型**：归档无按阵营标注的对手下一手，标签是"行动方条件下一手 token"（`docs/bench_s9_sequence.md` §2）。
- 意图接入两法皆负：辅助 loss pick −0.91pp [−1.52,−0.30]；候选特征 4-seed +0.30pp [−0.55,+1.15] 跨 0（`docs/agent_intent.md`）。强绑定对手信念三种接入全失败（`docs/opponent_belief.md`）。
- 冠军始终是 `recent_window_prior`（Top-3 0.283/0.290），所有对手模型落后 8–12pp。

**Open**：需要"按阵营标注的对手下一手"才能从条件频率升级为真正的响应模型；否则只能做平滑频率估计。

### ④ BP 博弈搜索层 — 机制跑通，收益为负

**Closed**
- 三消融全量（3,463 局/55,487 决策，8 折 LOTO）：+搜索 bc_kb_srch 系列级 ban **−1.771pp**、pick **−1.469pp**（`docs/three_ablations_report.md` §5）。
- 可信裁判重做：换决策点 AUC 0.644 的 lineup→win 裁判，win 臂 Top-1 49.3%→21.9%、Top-3 84.5%→59.4%；裁判分机械 +14.7pp，但大场胜负 AUC 0.4125 [0.215,0.610]，且 rollout 把真实阵容裁判 AUC 0.809 削到 0.64–0.66——**目标错配是主因**（`docs/search_credible_judge.md`）。
- 探索 B/C：合法率 100%，但 V_AUDIT greedy 0.0563 > beam 0.0519 > puct 0.0509；权重扰动稳定率仅 **27.2%**；C 跨局资源代理分 +0.0085 [−0.0017,+0.0188] 跨 0（`reports/search_b_protocol_results.md`、`search_c_protocol_results.md`）。
- 统一 bench：搜索族优于静态 meta 但劣于窗口先验；PIMC 概率崩溃 NLL 8.975 / ECE 0.829；**隐藏对手信息后搜索表现不变**——"信息优势"是幻觉（`docs/bench_p1_search.md`、algorithm_panorama §4.2/4.8）。
- 求解器不是瓶颈：CP-SAT 与 ILP 逐点完全相同（`reports/bench_p3/CONCLUSION.md`）。
- 均衡族全线负：rm+/cfr+/dcfr/qre Top-3 −16.7~−18.3pp，ECE 0.37–0.47。
- 文献账本同样警告：MuZero Unplugged 全 MCTS 在低覆盖/模型不准/低算力失效，一步 ROSMO 以 5.6% 时间得分 +43%（`docs/survey_2021_2026/README.md` §3）。

**Open**：只有在可信价值/裁判建立后才值得重开搜索；裁判的正确定位是**评估器而非方向盘**。

### ⑤ 系列赛决策层 — 规则信息可用，最优策略不可识别

**Established**
- 系列 DP 递归接入全局 BP 已用池：vs marginal ΔTop-3 **+2.83pp** [+1.40,+4.52]、ΔNLL −0.032（`reports/bench_p3/CONCLUSION.md`）。
- 跨局指纹弱存在：重复上局 ban 0.96/5、Jaccard 0.12，无"复仇 ban"（输 0.36 vs 赢 0.42，方向相反）（`docs/bp_series_framework.md` §2.2）。
- v29np 纯 OOS 完整 BO7 盲测 vs 无策 D4.0：Top-3 35.6% vs 23.6%，**+12.07pp** [+8.64,+15.62]（`reports/bo7_blind_oos.md`）——这是模仿轨道的强证据，不是决策质量证据。

**Closed**
- S12：game_index_prior vs 冠军 −13.75pp [−16.56,−11.77]；opp_adapt_prior −1.82pp [−2.81,−0.68]。教练分布随局序变化（JS 0.231）来自**合法集收缩**而非可预测信号（`reports/bench_series_adapt/CONCLUSION.md`）。
- 结构性发现：全局 BP 已把对手前局 pick 移出我方合法集，"ban 对手常用英雄"机制在 benchmark 中**不可检验**（0/440 ban 决策可 bump）。
- 系列 DP 用代理 p（meta 胜率代理，单局 AUC≈0.61）；真实第 7 局盲选允许英雄重复、全局 BP 不适用，修正后 `blind_g7_batch` 未证实批次优势（S10/S10b）。

**Open**：系列赛"最优资源分配"需要可信单局 p 或逐手奖励；当前只能做描述性资源视图。

### ⑥ 决策解释与回测 — 尺子可用，解释不可信

**Established**
- 统一 harness 与聚类 bootstrap 是可复用的评测基础设施；S7 全量复验把单 seed 正信号降级为负，是负结果流程的范例（`reports/bench_s7_confirm/CONCLUSION.md`）。
- 单通道理由路由 `explain.py` 已接入服务；盲评口径是"AI 建议是否进入专家正确集合"，不是胜率（`docs/blind_eval_prereg.md`）。

**Closed**：解释通道是弱标签自证，关系表非 as-of；KB 与专家决策脱节（见①），因此 CoT 理由会是编造的（`reports/llm_bp_final_verdict.md` §3 追加诊断）。

---

## 2. 统一解释：为什么最朴素的方法最强

1. **版本漂移是主要可预测信号**。60 天窗口最优：14/30/60/120/240 天 NLL 3.654/3.597/3.564/3.635/3.724；延长引入旧版本噪声、缩短样本不足（`docs/algorithm_panorama_report.md` §4.4）。滚动 test 起点下近期窗口对全历史的 Top-1 增益从 2025-09 的 +0.0007 递增到 2026-08 的 +0.0413，4/5 切点显著（`reports/research_conclusions_202611.md` §2）。
2. **全局 BP 的约束信息免费可用**。关掉后窗口先验 Top-3 −7.6pp、NLL +0.19——规则本身携带信息，且吸收了许多"反制"机制。
3. **代理奖励与真实目标错位**。meta 使用率构造的 `proxy_game_win` 无法表达协同/针对，优化它使策略离开教练分布——离线 RL 与 PPO 全线负的根因。
4. **信息没有被真正接入策略**。隐藏对手选择后搜索表现不变；但队伍风格聚类是真实可用的（DRON +3.1pp），只是量级远小于时间效应。
5. **标签是重建的**。离线标签由最终阵容按模板重建，同队连选块内顺序不可辨识；123 局审计 Pick 仅 75/123 完全一致，槽位一致率 95.61%（`docs/sequence_audit.md`）。S11 反事实：只用排序集合重建时，序列模型被低估 **−7.06pp Top-3 / +0.733 NLL**（`reports/bench_label_audit/CONCLUSION.md`）。
6. **91m 快照回写当日赛果**：lag0 AUC 0.808 → lag1 0.497，污染早期正结果；必须滞后 ≥2 天（`reports/leak_audit.md`）。

---

## 3. 真正开放的研究问题（按可行性排序）

### Q1 ★★★ 时间/版本机制：冠军为什么赢，能否更强？（现有数据可做）
- **假设**：近期窗口的优势来自版本 change-point；按英雄重做日期做分段加权或变点检测，可在同口径下优于固定 60 天窗口。
- **证据支持**：窗口增益随时间递增；英雄重做严格过滤后仅剩 2,450/9,857=24.9% 局（`docs/hero_rework_filter.md`）；GroupBalance 在时间切分 R 下最差赛事段 +1.52pp [+0.65,+2.39]，但完全未见赛事 F 下消失（`reports/group_dro_conclusion.md`）。
- **设计**：沿用 V3 滚动起点 R1/R2/R3/FINAL/BLIND（`docs/RESEARCH_LAB_V3_FORMAL.md`），固定候选池与 base logits；臂 = 固定 60 天 / 指数时间衰减 / GroupBalance / 二者组合 / 重做感知分段；主指标 Top-3、配对差 + 系列赛聚类 bootstrap；预注册阈值 ≥4/5 折为正且 CI 下界>0，多 seed。
- **kill criteria**：任一滚动起点方向反转即 `insufficient_evidence`；BLIND 只跑一次。
- **执行状态（2026-11-22）**：已按预注册跑完 O1=2026-04 / O2=2026-06 / O3=2026-08 / O4=2026-10
  （4 seeds、全量决策、系列赛聚类 bootstrap、BLIND 未动）。ΔTop-3（recent−lagged meta）分别为
  **+0.0889 CI [+0.063,+0.114]、−0.0019 [−0.017,+0.014]、+0.1009 [+0.086,+0.116]、+0.0764 [+0.061,+0.093]**。
  O2 方向反转 → **H1 no_evidence**；Δ(O4)−Δ(O1)=−0.0125 CI [−0.043,+0.018]、相邻三对仅 1 对非负 →
  **H2 no_evidence**。事后分层显示 O2 例外不能用赛制构成解释（BO5 子集：其他起点 +0.083~+0.100，O2≈0）。
  结果仅为 **DIAGNOSTIC**（版本契约 degraded、审计项 1 blocked），不得作 ACTIVE 主结论。
  产物：`docs/prereg_window_rolling.md`、`scripts/experiment_window_rolling.py`、
  `scripts/report_window_rolling.py`、`reports/bench_window_rolling/`、`reports/window_rolling_conclusion.md`。
  **结论**：近期窗口效应存在但不是跨期稳定常量——O2 的失效说明"窗口红利"依赖具体赛事窗口，
  不能外推；Q1 的原始假设（版本 change-point 机制稳定地驱动窗口优势）未获支持。

### Q2 ★★★ 时序信号来源分解（现有数据可做）
- **假设**：S9 GRU 的 +3.39pp 来自 BP 交互的序贯结构，而非队伍身份；把序列特征与窗口先验融合有独立增益。
- **关键对照**：S7 已证明队伍条件频率复现不出 DRON 排序增益；需做"DRON 去掉队伍条件频率"与"GRU + 窗口先验融合"两臂，并在真实 forward 数据上复制。
- **判据**：相对 `recent_window_prior` 的配对 Top-3 Δ，4 seed、5,000 次聚类 bootstrap；NLL 同步报告（S7 的教训：排序未证实但 NLL 微改善不足以升级）。

### Q3 ★★ 标签噪声下的结论稳健性（现有数据可做）
- **问题**：所有监督/序列类结论建立在重建标签上；S11 显示排序集合口径会系统性低估序列模型 7pp。
- **设计**：在唯一有真实逐手 `bp_list` 的子集（127 局可比对 / 44 局 forward）上重跑关键算法，量化"重建标签 vs 真实时序"的排序与幅度差；输出一张"哪些结论对标签噪声敏感"的审计表。
- **价值**：这是把已有正/负结论定级的必要前置，而不是新算法。

### Q4 ★★ 可信价值评估器（需新数据，长周期）
- **Gate**（`docs/value_credibility_protocol.md` §4）：控制赛前强度后阵容 g 解释 p8 残差，至少一个 g 同时满足 ΔR²>0.02、partial_r>0.15、cluster CI 下界>0、shuffle p95<实际、fold_sign≥4/5，且有结果验证的评估器。
- **缺口**：当前仅 188 局 / 56 大场 minute 快照，目标 300–500（诊断估计 500–1,000 局，×2 通过率 9%、×4 为 20%）。**在此之前不要重开搜索/RL/OPE 线。**

### Q5 ★ 对手响应可识别性（需新数据）
- 需要按阵营标注的对手下一手标签。当前只有行动方 next-token，无法区分"对手策略"与"教练行为语法"。
- 没有该标签时，对手模块只能做平滑条件频率，不能宣称响应分布或 best response。

### Q6 ★ 解释有效性（需先修知识库）
- 需把 KB 从 4.5% 密度扩充并验证能解释专家选择（当前关系得分差仅 +0.0075）。在此之前不做 CoT 监督——理由会是编造的。
- 盲评需从单评委 40 题扩展到多教练、多样本。

### 明确不再重试（已证伪或结构性不可行）
Q(s,a) 学真实胜负（Top-1 2.12%、融合降至 39.21%）；零价值上的 MCTS/PUCT；单步 IPS / 轨迹 OPE（ESS 1–2/165）；未滞后 91m 优化；机制互补预测下一个发明组合（recall@5=0）；当前任务形式下的 LLM-BP（四轮全随机水平，训练≈random-lora，特征打乱不掉）；大模型 v41（B0 FAIL）、L2 软标签（16/16 更差）、MoE/教练蒸馏、ILP/CP-SAT 换求解器、切换赛事的 DRO 外推。

---

## 4. 数据获取优先级（解锁层次的前提）

| 优先级 | 缺的数据 | 解锁 |
|---|---|---|
| P0 | per-hand 即时奖励或经赛事结果验证的 lineup→win 评估器（目标 300–1,000 局 minute 快照） | 层②④，B 层判定 |
| P0 | 全历史带时间戳的真实逐手 `bp_list`（现仅 127 局可比对） | 层③⑥，标签去噪 |
| P1 | 按阵营标注的对手动作/意图 | 层③真正的响应模型 |
| P1 | 独立英雄上线日期 ≥95%、match 级赛事版本映射、可读 as-of 技能数值 | 层①版本知识 |
| P2 | 多教练盲评（现单评委 40 题）、职业训练赛对照选择 | 层⑥解释有效性、C 层 |

---

## 5. 需要复核的口径冲突

**已核清（2026-11-22）：此处曾记录的"口径冲突"是工具性事故，不是真实矛盾。**

`validate_expert_alignment.py` 原先把所有标签集的结果都写死到同一 `reports/expert_alignment.md`。
一次探索性测试用 `--labels process_labels.parquet`（对局内推塔价值，4,958 组）覆盖了主报告，
写入 D1=+0.00253 / D2=+0.0366，这才是综述原先看到的数字。协议 §8 的 0.0979 是**正确的**
combo 标签结果。已修复：脚本现在按标签 stem 写 sidecar（`expert_alignment_<stem>.*`），
非默认标签不再覆盖主报告；并用默认 combo 标签重跑，`reports/expert_alignment.json/.md`
已恢复为 D1=+0.0979 [0.0948,0.1052]、D2=−0.141、5,583 组、PASS。

但请注意 **PASS 仅指去热度混杂检验本身**；按协议 Gate B 的配对训练仍为 FAIL
（ΔNLL +0.056 [0.022,0.142]，`reports/gate_b_combo.md`），该路线整体仍关闭。D 组 PASS 只说明
combo 统计对专家选择有超出热度的解释力，不代表能当训练价值信号。

---

## 6. 引用索引

核心报告：`reports/research_conclusions_202611.md`、`docs/algorithm_panorama_report.md`、
`docs/three_ablations_report.md`、`docs/search_credible_judge.md`、`reports/value_credibility_a.md`、
`docs/value_credibility_protocol.md`、`reports/bench_p3/CONCLUSION.md`、
`reports/bench_seq_opponent/CONCLUSION.md`、`reports/bench_series_adapt/CONCLUSION.md`、
`reports/bench_label_audit/CONCLUSION.md`、`reports/bo7_blind_oos.md`、
`reports/llm_bp_final_verdict.md`、`reports/group_dro_conclusion.md`、
`docs/survey_2021_2026/README.md`、`docs/sequence_audit.md`、`docs/leak_audit.md`。
