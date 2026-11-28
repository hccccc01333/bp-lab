# KPL BP 算法全景对比报告（可复现，工业决策版）

> 版本：2026-11-20（轮 2）。本文只汇总已实际运行并有原始输出的结果；
> 未实现/未跑的算法只在"清单"与"待办"中出现，不混入排行榜。
> 数据、命令、判定文件全部在仓库内，按 §7 可逐步复现。

---

## 1. 问题定义（为什么不是普通推荐问题）

BP 是 20 手（4 ban + 6 pick + 6 ban + 4 pick）的**不完全信息序贯博弈**，
叠加 BO3/BO5/BO7 系列赛、全局 BP 的跨局英雄池、G7 的 10 手同时盲选。
每一步都改变后续合法动作集与对手信念，因此不是"预测一个英雄"那么简单。
本项目把可评价的结论严格分成三层：

| 层 | 含义 | 当前状态 |
|---|---|---|
| A 一致率 | 与教练实际动作的一致程度 | **可测，本文全部结果属于此层** |
| B 决策质量 | 某动作是否"更好" | 无可信价值模型，不可测 |
| C 实战胜率 | 上线后是否赢更多 | 无在线/OPE，不可测（IPS ESS 1–2/165） |

**任何"某算法更强"的表述都只指 A 层**，不能跨到 B/C。

---

## 2. 算法清单与实现状态

调研覆盖 10 族、约 100 个 2021–2026 新老方法（索引见
[`survey_2021_2026/README.md`](survey_2021_2026/README.md)）。
已在统一 harness 中实现并跑出结果的 **37 个**：

| 族 | 已实现算法 | 判定 |
|---|---|---|
| 模仿/序列 | `coach_imitation_surrogate`, `listnet_hero_id`, `masked_bc`, `behavior_transformer` | 代理可用但显著弱于窗口先验；listwise 无显著优势 |
| 频率/先验 | `uniform_legal`, `meta_prior`, `meta_prior_lagged_91m`, **`recent_window_prior`** | **窗口先验为全局最强，已可部署** |
| 组合优化 | `ilp_lineup` | 显著更差、延迟 104ms，关闭 |
| 系列 DP | `series_dp_marginal` | 显著更差、代理输入，关闭 |
| 约简博弈 | `rm_plus_reduced`, `cfr_plus_reduced`, `dcfr_reduced`, `qre_logit` | 全线负，ECE 0.37–0.47，关闭 |
| 搜索/规划 | `pimc_determinization`, `gumbel_mcts_lite`, `one_step_rosmo` | 优于静态 meta 但劣于窗口先验；信息集真空洞，关闭 |
| 离线 RL | `discrete_iql`, `discrete_cql`, `td3_bc_discrete` | NLL +3.4~+4.2 vs BC，关闭 |
| 策略梯度 | `masked_ppo`, `masked_ppo_bc_warm` | 劣于 BC，BC 预热反而更差，关闭 |
| 组合优化 | `cpsat_lineup`, `bwk_primal_dual`, `lazy_submodular_greedy` | CP-SAT 与 ILP 输出完全相同；求解器不是瓶颈，关闭 |
| 对手建模 | `dron_opponent_embed`, `psro_lite_br` | DRON-lite 是首个超越静态 meta 的正信号（+3.1pp Top-3、−0.386 NLL），但仍弱于窗口先验 |
| 系列赛 DP / 盲选 | `series_dp_full`, `blind_g7_batch` | 全 DP 状态比边际 DP 小但显著地好；代理值仍是瓶颈 |
| 条件频率归因 | `team_conditional_prior`, `team_conditional_recent` | 队伍条件复现不出 DRON 增益；与窗口组合仅 NLL 微改善，排序未证实 |
| 序列对手 | `seq_opponent_gru` | 序列 next-token 模型显著优于浅层 DRON（+3.4pp Top-3），仍落后窗口先验 8pp |
| 系列赛自适应 | `game_index_prior`, `opp_adapt_prior` | 位置分桶与对手前序调整均显著劣于窗口先验；ban 端反制机制已被全局 BP 规则吸收 |
| BTL 胜负强度 | `btl_hero_strength`, `btl_lineup`, `btl_one_step` | β 作为独立先验有效（Top-1 最高），但作为 ILP/搜索的代理系数显著更差 |

未实现但已写进全景与优先级：`behavior cloning transformer` 的完整版、MuZero Unplugged/Reanalyse
（覆盖率门槛未达，按综述判非优先）、CP-SAT/Bandits with Knapsacks、Pipeline PSRO、
FQE/DR/AIPW（缺倾向得分与可信 Q）、DRON 式对手嵌入、JueWuDraft-lite（缺内部数据）。
详见 `docs/survey_2021_2026/README.md` §3–4。

---

## 3. 统一评测口径

- **切分**：train ≤2026-08-31；val 2026-09；test 2026-10（165 局 / 41 系列赛 / 3,300 决策）；
  forward 2026-11 在归档中为空，报告 N/A，不伪造。
- **指标**：Top-1/3/5、NLL、Brier、ECE、熵、非法率、延迟；按 phase/game_index/bo/side 分层。
- **统计**：系列赛聚类 bootstrap（B=1000~5000）、Wilson CI、符号检验、多 seed（42/43/44/45）。
- **纪律**：每个批次先写 `docs/prereg_*.md` 锁假设与阈值，再运行；不得事后改判据。
- **泄漏规则**：91m 式快照必须滞后 ≥2 天；同日对局不进频率先验。
- **硬件**：CPU-only（i5-10200H 4c/8t，16GB），torch CPU build，无 CUDA。

---

## 4. 横评结果（按批次）

### 4.1 P0 基线（13,200 决策 / 4 seed，完整 test）

| 算法 | Top-3 | NLL | 对 meta 的 ΔNLL [CI] |
|---|---:|---:|---:|
| **`recent_window_prior`** | **0.285** | **3.547** | **−1.046 [−1.083,−1.002]** |
| `meta_prior_lagged_91m` | 0.208 | 4.193 | −0.410 [−0.426,−0.394] |
| `coach_imitation_surrogate` | 0.213 | 4.263 | −0.348 [−0.381,−0.312] |
| `meta_prior` | 0.153 | 4.604 | — |
| `series_dp_marginal` | 0.121 | 4.644 | +1.085 vs recent |
| `ilp_lineup` | 0.141 | 5.152 | +1.596 vs recent |
| `uniform_legal` | 0.060 | 4.757 | +0.153（更差） |

判定：H1/H2/H3/H4 全 PASS；非法率 0。详见 `reports/bench_p0/CONCLUSION.md`。

### 4.2 P1 首批（600 决策 / 2 seed）

`recent_window_prior` Top-3 0.283 / NLL 3.573 仍为第一。
- `one_step_rosmo` ΔNLL vs meta −0.887 CI [−0.949,−0.822]，Top-3 +11.1pp，但输给窗口先验（ΔNLL +0.165 vs recent）；
- `gumbel_mcts_lite` ΔNLL vs meta −0.825，同样输给窗口先验；
- `pimc_determinization` NLL 8.975（vs meta +4.36），投票分布过度自信，不可部署；
- 均衡族 Top-3 −16.7~−18.3pp vs recent，ECE 0.37–0.47；
- `listnet_hero_id` vs `masked_bc`：Top-3 Δ+1.9pp CI 跨 0，NLL +0.279 CI 正 → listwise 无优势。

详见 `reports/bench_p1/CONCLUSION.md`。

### 4.3 P2 离线 RL / 策略梯度（600 决策 / 2 seed）

| 算法 | Top-3 | NLL | vs BC ΔNLL [CI] |
|---|---:|---:|---:|
| `masked_bc` | 0.100 | 4.480 | — |
| `masked_ppo` | 0.052 | 4.741 | +0.284 [+0.203,+0.364] |
| `discrete_iql` | 0.065 | 7.762 | +3.369 [+3.110,+3.634] |
| `td3_bc_discrete` | 0.067 | 7.875 | +3.470 [+3.196,+3.747] |
| `discrete_cql` | 0.063 | 8.562 | +4.162 [+3.883,+4.441] |
| `masked_ppo_bc_warm` | 0.013 | 4.995 | +0.536 [+0.419,+0.652] |

全部显著劣于 BC，且远劣于窗口先验（ΔNLL −1.17 ~ −4.25）。
详见 `reports/bench_p2/CONCLUSION.md`。

### 4.4 条件消融矩阵（强调的"换条件/削减条件"）

| 轴 | 结果 | 判定 |
|---|---|---|
| **S4 窗口长度** 14/30/60/120/240 天 | NLL 3.654/3.597/**3.564**/3.635/3.724；60 天显著最优 | 部署默认 60 天 |
| **S2 全局 BP** on/off | 关掉后窗口先验 Top-3 −7.6pp、NLL +0.19；优势方向不变但缩水约 40% | 规则约束本身携带信息 |
| **S5 训练样本** 10/50/100% | 窗口先验 10% 数据下 NLL +0.214 CI 正；学习类不敏感，BC 50% 反而更好；学习类与窗口先验差距随数据减少而缩小但未反超 | 瓶颈是目标函数/信息，不是样本量 |
| **S3 信息集** full/隐藏对手选择 | 频率算法完全不变；Gumbel/ROSMO 也无显著变化；PIMC NLL 反而改善（过度自信投票 artifacts） | 搜索类的"信息优势"是幻觉 |
| **S1 赛制** test BO5/BO7、train BO3 | 窗口先验对 meta 的 ΔNLL −1.02 / −1.09 / −1.13（样本内）；BO7 vs BO5 差异 CI 跨 0 | 优势对赛制不敏感，无需按 BO 单独调参 |

详见 `reports/bench_conditions*/CONCLUSION.md`。

### 4.5 P3：组合优化 / 对手建模（600 决策 / 2 seed）

- `cpsat_lineup` 与 `ilp_lineup` 在 600 决策上逐点完全相同（Δ=0）——
  **求解器不是瓶颈**，换 OR-Tools/CP-SAT 无意义（`reports/bench_p3/CONCLUSION.md`）；
- `dron_opponent_embed` 相对静态 meta：Top-3 **+3.14pp** CI [+1.80,+4.66]、
  NLL **−0.386** CI [−0.454,−0.313] —— 首个独立正信号，但仍显著弱于窗口先验；
- `series_dp_full` 比 `series_dp_marginal` 小但显著更好（Top-3 +2.83pp、NLL −0.032）；
- 所有 P3 方法仍不敌窗口先验。

### 4.6 S7 归因与复验（正信号的正确降级）

- 600 决策：直接用队伍 ID 的条件频率**复现不出** DRON 的排序增益
  （DRON vs team：+5.40pp Top-3、−0.258 NLL），说明增益来自潜在风格聚类而非队伍身份；
- `team_conditional_recent` 曾在 600 决策上显示 Top-3 +0.86pp（CI 下界≈0）→ 标记 PROMISING；
- **全量 13,200 行 4-seed 复验**：Top-3 Δ+0.12pp CI [−0.22,+0.48] **不显著**；
  NLL Δ−0.0128 CI [−0.0169,−0.0087] 显著但极小（`reports/bench_s7_confirm/CONCLUSION.md`）
  → 结论降级为"排序未证实"，冠军基线未被超越。这是负结果流程的范例。

### 4.7 覆盖审计（为何不是"所有算法都实现"）

| 族 | 已实现/横评 | 未实现原因 |
|---|---|---|
| 01 博弈求解 | RM+/CFR+/DCFR/QRE 约简版 | MCCFR 全规模信息集不可数；NFSP 需在线 self-play |
| 02 对手建模 | DRON-lite、PSRO-lite、队伍条件 | 完整 DRON 需 RNN 辅助标注；league/PSRO 需模拟器 |
| 03 策略优化 | Masked BC/PPO、IQL/CQL/TD3+BC、ListNet/BeT | SAC 离散版与 IQL 目标重叠，优先级低 |
| 04 规划搜索 | PIMC / Gumbel / ROSMO | MuZero Unplugged/EfficientZero/DreamerV3 在 4c CPU + 无可信模型下是算力陷阱（文献账本已记录负结果） |
| 05 离线 RL | 三个离散版 | FQE/DR 见仓库中已有 `scripts/ope_*.py` 诊断（ESS 1–2/165，结构性不可行） |
| 06 模仿 | 四个算法 + 大样本复验 + 温度诊断 | 完整 Behavior Transformer 需更长序列与更大算力 |
| 07 组合优化 | CP-SAT(MILP)、BwK、次模贪心、ILP | OR-Tools 未安装，已用 SciPy HiGHS 等价实现 |
| 08 博弈数学 | 系列 DP、QRE、均衡族 | EFCE/均值场/机制设计理论诊断为主，当前不可部署 |
| 09 领域系统 | 代理价值 + 盲选批次 | JueWuDraft 等内部系统/数据不可得 |
| 10 评测 | 聚类 bootstrap、Wilson、多 seed、OPE 诊断 | 在线 A/B 需部署，OPE 前置条件不满足 |

**结论**：所有在当前数据/算力下**可运行且有信息量**的方法都已实现并进入横评；
未实现项均为缺数据、缺模拟器、算力不可行或方法学上无前置条件，且已在综述中写明理由。

### 4.8 2026-11 真实逐手 forward OOS 复验（第一次时间外评测）

从实时胜率预测系统归档找到 8 场系列赛 / 44 局的 `bp_list`（真实时序，
camp1=blue，4禁→6选→6禁→4选），转换为 benchmark 可读格式后跑 4 seed / 3,520 行
（`reports/bench_forward/CONCLUSION.md`）：

- **H1 PASS**：`recent_window_prior` vs meta ΔTop-3 **+14.17pp** CI [+11.15,+17.60]、
  ΔNLL **−1.085** CI [−1.148,−1.022]，8/8 系列赛一致；与 10 月 test 的结论几乎相同。
- **H2 PASS**：14 个对手相对冠军的 Top-3 配对差 CI 上界全部 ≤ 0，没有任何算法反超。
- **H3 PASS**：DRON 的正信号在真实 forward 数据上复制（+2.75pp Top-3、−0.365 NLL）。
- **H4 PASS**：ListNet 的 NLL 缺陷复制（+0.330 vs BC）。
- S7 的降级结论也复制：队伍条件+窗口 Top-3 +0.05pp CI 跨 0，仅 NLL −0.013 微改善。
- PIMC 概率崩溃复制（NLL 8.985、ECE 0.829）——真实数据上确认不是可用概率模型。

**边界**：44 局 / 11 月前 8 天；3 局第 7 局盲选无 bp_list 排除；仍是与真实教练逐手动作的
一致率，不是胜率。已确认可信胜率标签不存在，因此 B/C 层结论仍无法推进。

### 4.9 续研：跨赛事稳健性、序列对手、真实盲选

- **S8 跨赛事**（`reports/bench_leagues/CONCLUSION.md`）：近期窗口对 meta 的优势在 2026 四个赛事中
  全部显著（Top-3 +6.2~+11.9pp，NLL −0.89~−1.03），方向一致但强度有异质性；
  91m 滞后快照在四赛事均显著更弱。
- **S9 序列对手**（`reports/bench_seq_opponent/CONCLUSION.md`）：GRU next-token 模型在真实 forward 上
  vs meta +6.13pp Top-3 / −0.357 NLL；**vs DRON-lite +3.39pp** CI [+1.46,+5.23]，
  说明 BP 时序结构本身携带超出队伍风格聚类的信息；但冠军仍领先 8.03pp。
- **S10/S10b 真实盲选**（`reports/bench_blind_real/CONCLUSION.md`）：发现规则事实——
  巅峰对决第 7 局允许英雄重复，全局 BP 不适用；修正后 6 个真实 batch 上
  `blind_g7_batch` 的 top-5 与频率先验并列，top-10/NLL 均更差，未证实批次机制优势。
  n=6，仅描述性，不宣称显著性。

### 4.10 续研：标签审计与系列赛自适应（均得负结果）

- **S11 双标签审计**（`reports/bench_label_audit/CONCLUSION.md`）：44/44 局的 (phase,side)
  结构与 `build_sequence(5)` 完全一致，历史归档 99.1% 的列表未排序（保留自然顺序），
  支持"标签无误"的判断。但反事实地只用排序集合重建时，所有算法都被系统性低估，
  序列模型受伤最重（−7.06pp Top-3、+0.733 NLL）且学习类排序改变——
  **只有集合级归档时不能相信监督/序列类结论**，频率类稳健。
- **S12 系列赛自适应**（`reports/bench_series_adapt/CONCLUSION.md`）：
  `game_index_prior` 显著劣于冠军（−13.75pp）、`opp_adapt_prior` 也略差（−1.82pp）；
  教练分布确实随局序变化（JS 0.231），但变化来自合法集收缩而非可预测信号。
  结构性发现：全局 BP 已把对手前序 pick 移出我方合法集，故"ban 对手常用英雄"机制
  在 benchmark 中不可检验——多轮博弈的许多反制策略已被规则吸收。

### 4.11 BTL 英雄强度：价值输入路线关闭

`reports/bench_btl/CONCLUSION.md`：从 9,653 局胜负拟合 BTL（队伍效应 + β_h + 位置，120 天半衰期）。
β 作为独立先验 vs meta +13.28pp Top-3 / −0.813 NLL，Top-1 (0.132) 甚至高于冠军 (0.118)；
但 `btl_lineup` 比 `ilp_lineup` 差 1.20pp，`btl_one_step` 的 NLL 也比 `one_step_rosmo` 显著更差。
**结论**：胜负学到的英雄强度可用于先验，但放进组合优化/搜索会放大混杂噪声。
结合 P3（换求解器无效）与 S9/S12（加时序/对手/位置信息无效），
"升级价值输入让搜索族翻身"的路线正式关闭。

---

## 5. 统一解释：为什么最强的是最朴素的方法

1. **版本漂移是主要可预测信号**。KPL 版本/英雄强度随时间变化，60 天窗口既覆盖当前版本又过滤旧版本；
   延长到 240 天会引入旧版本噪声，缩短到 14 天样本不足（S4 的 U 形）。
2. **全局 BP 的约束信息免费可用**。已用英雄被排除使合法集收缩，教练行为更集中；
   去掉约束后所有方法都变差（S2）。
3. **代理奖励与真实目标错位**。meta 使用率构造的 `proxy_game_win` 无法表达阵容协同/对手针对，
   优化它会让策略离开教练分布——这解释了离线 RL/PPO 的一致负结果（P2）。
4. **信息没有被真正接入策略**。隐藏对手选择后搜索算法表现不变（S3），说明 P1 的增益来自先验分布塑形，
   而非对状态的有效推理；相反，**队伍级风格聚类信息是真实可用的**（DRON 在静态 meta 之上
   +3.1pp Top-3），只是量级远小于版本时间效应。
5. **标签是重建的**。离线标签由最终阵容按 `build_sequence` 模板重建，连选块内顺序不可辨识；
   这给所有监督/RL 方法带来同一偏差，也限制了它们的上限。

---

## 6. 工业落地判定

**可部署**：`recent_window_prior`（60 天窗口，滞后 ≥2 天，按 phase/bo/side 分层）。
便宜（~1–3ms）、可解释、在唯一干净 test 切分上全面第一。

**有条件可用、需 OOS 复验**：`one_step_rosmo` / `gumbel_mcts_lite`
（优于静态 meta 但劣于窗口先验）；`dron_opponent_embed`（首个超越静态 meta 的正信号，
但完整复现需队伍风格标注，且全量复验尚未做）；`team_conditional_recent`
（仅 NLL 微改善 −0.013、排序未证实，不建议承担对手识别成本）。

**已关闭的路线**：ILP/CP-SAT（求解器不是瓶颈）、系列 DP 主路线（代理输入下负）、
均衡/后悔族（不迁移）、PIMC 式确定性化投票（概率崩溃）、离线 RL、PPO、
ListNet 单独做概率模型（oracle 温度也救不回 NLL）。
关闭含义是"在当前输入/标签条件下不投入"，不是数学上的不可能。

**已完成的数据条件**：2026-11 真实逐手 forward 对局已接入并完成 OOS 复验（§4.8）；
BP 槽位顺序经确认无误。

**仍缺、且卡住 B/C 层的数据**：
- 可信的赛后胜率/局内状态标签或可识别的倾向得分（OPE 当前 ESS 1–2/165）；
- 对手风格/意图标注（DRON 完整复现的必要输入，当前只有轻量机制代理）。

---

## 7. 复现命令

```bash
# P0（完整 test，4 seed，约 30 分钟 CPU）
python -I scripts/bench_smoke.py --split test --sample 100000 --seeds 42 43 44 45 \
  --n-boot 5000 --out-dir reports/bench_p0
python -I scripts/analyze_bench_p0.py --csv reports/bench_p0/<timestamp>_per_decision.csv

# P1 / P2（抽样，2 seed）
python -I scripts/bench_smoke.py --split test --sample 300 --seeds 42 43 \
  --n-boot 5000 --out-dir reports/bench_p1
python -I scripts/bench_smoke.py --split test --sample 300 --seeds 42 43 \
  --n-boot 5000 --algorithms uniform_legal meta_prior recent_window_prior masked_bc \
  discrete_iql discrete_cql td3_bc_discrete masked_ppo masked_ppo_bc_warm \
  --out-dir reports/bench_p2
python -I scripts/analyze_bench_p1.py --csv reports/bench_p1/<timestamp>_per_decision.csv
python -I scripts/analyze_bench_p2.py --csv reports/bench_p2/<timestamp>_per_decision.csv

# 条件轴
python -I scripts/bench_smoke.py --split test --sample 300 --seeds 42 \
  --recent-window-days 14 --out-dir reports/bench_conditions
python -I scripts/bench_smoke.py --split test --sample 300 --seeds 42 \
  --no-global-bp --out-dir reports/bench_conditions
python -I scripts/bench_smoke.py --split test --sample 300 --seeds 42 \
  --train-fraction 0.1 --out-dir reports/bench_conditions_s5
python -I scripts/bench_smoke.py --split test --sample 100 --seeds 42 \
  --info-mode opponent_picks_hidden --out-dir reports/bench_conditions_s3
python -I scripts/bench_smoke.py --split test --bo 5 --sample 300 --seeds 42 \
  --out-dir reports/bench_conditions_s1
python -I scripts/bench_smoke.py --split test --bo 7 --sample 300 --seeds 42 \
  --out-dir reports/bench_conditions_s1
python -I scripts/bench_smoke.py --split test --sample 300 --seeds 42 43 \
  --n-boot 5000 --algorithms uniform_legal meta_prior recent_window_prior ilp_lineup \
  cpsat_lineup bwk_primal_dual lazy_submodular_greedy dron_opponent_embed psro_lite_br \
  series_dp_marginal series_dp_full blind_g7_batch --out-dir reports/bench_p3
python -I scripts/bench_smoke.py --split test --sample 100000 --seeds 42 43 44 45 \
  --n-boot 5000 --algorithms uniform_legal meta_prior recent_window_prior \
  team_conditional_recent --out-dir reports/bench_s7_confirm

# 2026-11 真实逐手 forward OOS（先转换，再跑）
python -I scripts/build_november_games.py
python -I scripts/bench_smoke.py --split forward \
  --games-path data/processed/games_with_nov.parquet \
  --as-of-date 2026-11-01 --train-cutoff 2026-09-01 \
  --sample 100000 --seeds 42 43 44 45 --n-boot 5000 --out-dir reports/bench_forward
python -I scripts/analyze_forward.py --csv reports/bench_forward/<timestamp>_per_decision.csv
```

所有输出带时间戳与 uuid，**不覆盖**历史结果；每个 manifest 记录 protocol version、
seed、切分窗口、快照滞后规则、算法 caveats 与既有负结果清单。

---

## 8. 边界（不可跨过的表述线）

- 历史评测只有 1 个联赛、41 个系列赛；forward 为 8 个系列赛 / 44 局 / 11 月前 8 天，仍非跨赛季大样本；
- 所有 Top-k 是与（重建的）教练动作一致率，不是胜率；
- 代理价值/奖励的算法均为机制检验，不得写成"提升 BP 决策"；
- 未实现的方法不进入排行榜；文献负结果来自外部论文，只作方向参考。
