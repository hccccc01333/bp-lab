# HoKDraftBench v0 评测协议 / HoKDraftBench v0 Evaluation Protocol

**Honor of Kings Draft Intelligence Benchmark / 王者荣耀 BP 智能基准**

> 状态 / Status: **协议草案（v0）**。本文定义评测口径，不声明任何数据集已发布，也不声明任何排行榜已上线。数据可得性逐项见 §3；不确定项一律标注 `TBD / 需确认`。
> Draft protocol (v0). This document defines metrics and rules; it does **not** claim a released dataset or a live leaderboard. Data availability is itemised in §3; uncertain items are marked `TBD / 需确认`.

---

## 1. 定位与原则 / Positioning and Principles

本基准标志研究定位从“参与 BP 算法竞争”转向“提供 BP 算法评价标准”。仓库中已有大量实验、预注册协议与负结果报告，但**原始数据并未随公开仓库发布**：`prematch_games_raw.jsonl` 位于外部项目，官方逐手 `bp_list` 位于外部项目，训练赛数据不可得，巅峰赛高分段 BP 存于私有存储，部分脚本依赖上述外部数据。因此本协议的首要原则是先声明“什么能被公开评分”，再定义指标。

This benchmark marks a shift from *competing in BP algorithms* to *providing evaluation standards for them*. The public repository contains experiments, preregistrations and negative-result reports, but **raw data are not published with it**: `prematch_games_raw.jsonl` and the ordered official `bp_list` live in an external project, scrimmage (training-match) data are unavailable, high-rank peak BP records live in private storage, and some scripts depend on those external sources. The protocol therefore first states what can be publicly scored, then defines metrics.

六条原则 / Six principles:

1. **行为保真度 ≠ 决策质量。** 公开层计分只衡量模型动作与教练/玩家实际动作的一致程度（behavioral fidelity），不衡量该动作是否提高胜率。教练一致率不得写成胜率证据。
   **Behavioral fidelity ≠ decision quality.** Public scores measure agreement with observed coach/player actions only; they never measure whether the action improves win probability. Coach agreement must not be reported as win-rate evidence.
2. **没有可信标签就不设计分榜。** 缺少独立、无泄漏的胜负/价值标签的任务，只能列为非计分开放问题，不得用代理分数伪装成排行榜。
   **No credible label, no scored leaderboard.** Tasks without independent, leakage-free outcome or value labels are non-scored open problems; proxy scores may not be presented as a leaderboard.
3. **数据出处先于分数。** 每个数字必须能指到仓库内已有报告；无法核实的发布状态写 `TBD / 需确认`，不得虚构已发布数据集。
   **Provenance before score.** Every number must trace to an in-repo report; unverified release status is `TBD / 需确认`; no dataset is invented.
4. **构造上防泄漏。** 时间留出、as-of meta、point-in-time 选手池、赛事/战队留出必须在数据构造层实现，而非事后修正。
   **Leakage-free by construction.** Temporal holdout, as-of meta, point-in-time player pools and league/team holdout are implemented at data construction time, not patched afterwards.
5. **配对、聚类、多 seed、预注册。** 只比较同一批决策上的配对差；bootstrap 按决策点/局/赛事聚类；固定 seed 与判定规则，先看规则再看结果。
   **Paired, clustered, multi-seed, preregistered.** Compare paired deltas on identical decision sets; cluster bootstrap at the decision/game/league unit; fix seeds and decision rules before inspecting results.
6. **可复现与可审计。** 提交必须携带数据版本、候选池定义、训练有效性与 lag 元信息；不满足者标记 `pending_reproduction`，不进入榜单。
   **Reproducible and auditable.** Submissions carry data version, candidate-pool definition, training validity and lag metadata; missing metadata yields `pending_reproduction`, not a score.

---

## 2. 任务分层表 / Task Tier Table

三层 / Three tiers:

| Tier | 任务 / Tasks | 是否计分 / Scored | 指标 / Metric | 分层理由 / Rationale |
|---|---|---|---|---|
| **Public leaderboard track** | T01 下一手 Ban、T02 下一手 Pick、T03 完整全局 BP 推演、T04 跨版本泛化、T05 跨战队泛化、T10 职业→大盘迁移 | 是（仅行为保真度）/ Yes (behavioral fidelity only) | Top-1 / Top-3，教练动作一致率 | 标签是已发生的、可核验的动作序列，评分不需要未观测的胜负标签；教练与大盘行为均可作为“实际动作”观测。Labels are observed, verifiable action sequences; no unobserved win label is required. |
| **Restricted track** | T06 教练风格识别 | 否（评估服务器内计分）/ No (server-side only) | 风格可辨识性 / 条件化差异（见 §4.6） | 需要教练身份标签（外部 `coach_tenures.csv`，176 行/41 教练，`confidence=medium`，双方覆盖 78.7%），来源含人工整理与公告，且涉及隐私/可得性限制；标签不可随公开数据下发，需评估服务器。Coach identity labels are external, human-curated (medium confidence) and availability/privacy constrained; labels must stay server-side. |
| **Open problems（非计分）** | T07 阵容价值评估、T08 未见组合发现、T09 系列赛资源分配 | 否 / No | 注册负结果与诊断量，不排名 | 无可信独立胜负/价值标签，或效应低于分辨率：T07 AUC≈0.51–0.61；T08 时间留出 recall@5=0；T09 可排除 ≥1.86pp/SD 效应。详见 §4.7–4.9。 |

显式理由（公开层）/ Explicit rationale for the public tier:

- T01/T02 的标签来自官方 `bp_list` 与教练实际动作，Top-1/Top-3 是标准的模仿保真度指标；仓库已证明“群体行为语法”可学，而“个体私有语法”不可学，因此任务边界清晰。
- T03 把动作扩展到整局 20 手，仍以逐手一致率为主指标，序列级完全匹配只作诊断；合法性违规必须为零。
- T04/T05 用时间/赛事或战队留出测试泛化，评分口径仍是动作一致率，不把跨版本胜负漂移（同 patch AUC 0.55–0.73 → 跨 +1 patch 0.46–0.55）当成行为分数。
- T10 目标分布是高峰赛/大盘玩家动作；公开 H5 的 1350+ 与职业 meta 几乎不相关（Pick 率 Spearman −0.007），所以只能测行为迁移，禁止宣称胜率迁移。

Explicit rationale (English): T01/T02 use observed official actions and standard imitation metrics; T03 extends to the full 20-hand sequence with per-decision agreement as primary; T04/T05 test generalisation across time/leagues/teams while keeping behavioural metrics; T10 targets observed peak-player actions and explicitly forbids win-rate transfer claims because ranked meta barely correlates with pro meta (Pick-rate Spearman −0.007).

**统一声明 / Standing statement:** 公开层的 Top-1/Top-3 与“教练动作一致率”在任何任务中都是 **behavioral fidelity**，**不是 decision quality**，也不构成“胜率提升”“超越教练”“阵容更强”的证据。
Public-track Top-1/Top-3 and coach-action agreement are **behavioral fidelity**, never **decision quality**, and never evidence of win-rate improvement, superiority over coaches, or stronger compositions.

---

## 3. 数据现状（核实后填写）/ Data Status (Verified)

### 3.1 已核实事实 / Verified facts

| 数据 / Data | 规模（仓库报告口径） | 公开可发布状态 / Release status | 依据 / Evidence |
|---|---|---|---|
| KPL 聚合对局 | **9,857 局 / 2,571 系列赛 / 2020-03-18 → 2026-10-27 / 28 个赛事** | 源文件 `prematch_games_raw.jsonl` 在外部项目，只读引用；本 checkout 中不存在。是否可再分发：`TBD / 需确认` | `reports/data_audit.md`；`README.md` §5.1 |
| 逐手顺序真值 | 官方 `bp_list`：`data/history/<league>/matches/*.json`，2,901 场 / 9,959 局 | 外部项目；顺序标签不可由集合归档反推（同队连选块内顺序不可辨识）。发布状态 `TBD / 需确认` | `README.md` §5.1、§5.2 |
| 系列赛胜者 | `prematch_series_raw.csv`：2,892 系列，2019 → 2026 | 外部项目；发布状态 `TBD / 需确认` | `README.md` §5.1 |
| BO7 盲测集 | **8 场 BO7 / 44 局 / 845 有效决策**（880 状态中 35 手因 KPL 6.2 规则判非法剔除）；2026-11 总决赛期，纯 OOS | 数值已写入 Markdown 报告；逐决策机器文件多为 gitignored。是否随基准发布：`TBD / 需确认` | `reports/bo7_blind_oos.md`；`docs/figures/bo7_sequence_accuracy.png` |
| 巅峰赛高分段 BP | 去重 **2,978 局**（59,560 行 BP）；另有 4,688 局逐手 BP；公开 H5 只覆盖到 1350+，2100–2500 记录在私有存储 | 私有存储需授权；**不可公开**。聚合报告已公开，原始数据不进入本仓库 | `dapan_bp/reports/D2_report.md`、`D8_report.md`、`SYNTHESIS_PHASE1.md`；`README.md` §5.3；`docs/data_sources.md` |
| 教练身份映射 | `coach_tenures.csv`：176 行 / 41 教练，`confidence=medium`；按队名+日期映射覆盖双方 78.7%（2,725/3,463 局） | 外部项目 + Liquipedia/公告整理；受限，不下发；见 T06 | `reports/coach_moe_real.md`；`README.md` §5.1 |
| 王者营地 H5 榜单 | 公开分享接口，按段位/分路 Top-10；无 2000–2500 精确分段 | 接口公开可用；原始快照不重新分发，需保留来源与抓取时间 | `docs/data_sources.md` |
| 玩家个人战绩 | 需登录态；仅哈希 id | 不公开（`.gitignore` 排除），不进入基准 | `README.md` §5.3；`docs/data_sources.md` §6 |
| 派生 parquet / 模型 / runs | `data/processed/*`、`data/models/*`、`runs/*` 均被 `.gitignore` 排除 | 需由脚本重建；不作为已发布数据宣称 | `.gitignore`；`docs/bench_harness.md` |

### 3.2 关键结论 / What this means

- 公开仓库当前发布的是**代码、协议、Markdown 报告与 SVG 图**；`reports/*.json`、`reports/*.csv` 与 `data/processed/*` 属于本地产物（gitignored）。**当前不存在已发布的 HoKDraftBench 数据集，也不存在排行榜。**
- The public repository currently ships **code, protocols, Markdown reports and SVG figures**; machine-readable reports and derived data are gitignored. **No HoKDraftBench dataset is published and no leaderboard is live.**
- 因此 v0 的全部公开层任务都是“协议就绪、数据发布待确认（TBD / 需确认）”，不是“已可提交”。受限层与开放问题不依赖公开数据发布。
- All public-track tasks are therefore protocol-ready with data release `TBD / 需确认`, not submission-ready. Restricted and open-problem tracks do not depend on a public data release.
- 复现外部数据时设置外部数据根目录环境变量（名称如 `KPL_SOURCE_ROOT`），**具体路径因环境而异，不写入仓库，也不写入本协议**。
- Reproduction uses an external data-root environment variable; concrete machine paths are environment-specific and are neither committed nor specified here.

---

## 4. 任务定义 / Task Definitions

指标通用记号 / Notation: 对每个决策点 $d$，模型在合法英雄集合 $A_d$ 上给出排序；$a_d$ 为实际发生的教练/玩家动作。Top-1 $= \mathbb{1}[\text{rank}_1=a_d]$；Top-3 $= \mathbb{1}[a_d\in\text{top-3}]$。所有绝对值只在同一协议内可比；主结论看配对差。
For each decision $d$, the model ranks legal heroes $A_d$; $a_d$ is the observed action. Top-1 and Top-3 are indicator hits. Absolute values are comparable only within one protocol; paired deltas are primary.

### 4.1 T01 下一手 Ban 预测 / Next-Ban Prediction — Public

- **定义 / Definition**：给定截至当前手的可见 BP 前缀、赛事版本与 as-of 元信息，预测下一手 Ban 英雄。
- **输入 / Input**：合法候选池（未被 Ban/Pick）、`side`、`phase`、`hand_index`、`game_index`、`as_of_date`、as-of meta 特征；若使用玩家池特征必须 point-in-time。
- **输出 / Output**：$A_d$ 上的完整排序与 top-3 列表。
- **指标 / Metrics**：Top-1、Top-3；诊断用 listwise NLL / Brier / ECE / 熵。历史参考：教练一致率 Top-1 长期约 29.5%（ban 侧），属历史诊断值，非全池官方分数。
- **数据切分 / Split**：严格时间留出（train < val < test，val 取训练末段系列）；LOTO 赛事留出作稳健性；禁止同赛事训练与测试。
- **基线 / Baselines**：`uniform_legal`、`meta_prior`、`recent_window_prior`、`coach_imitation_surrogate`（条件频率替身，**非部署版 selector**）。部署版 v29np 在统一协议下为 `pending_reproduction`：缺 `prematch_games_raw.jsonl` 的 20 维玩家池特征、checkpoint 训练口径未知；845 OOS 集上的 35.6% Top-3 来自 Top-15 union 受限候选池，不得当全池分数。
- **可用状态 / Status**：协议就绪；数据发布 `TBD / 需确认`。计分仅限行为保真度。

### 4.2 T02 下一手 Pick 预测 / Next-Pick Prediction — Public

- **定义 / Definition**：同 T01，动作改为 Pick；需满足全局 BP（同队前 6 局不可重复）与当局 Ban/Pick 合法性。
- **输入 / Output**：同 T01；输出必须为合法英雄排序。
- **指标 / Metrics**：Top-1、Top-3 + 校准诊断；历史参考 Top-1 约 23.5%（pick 侧），教练条件化先验 Top-1 仅 2.34%（全局 3.08%），说明个体条件化在公开行为里是负资产。
- **数据切分 / Split**：同 T01；另按 `game_index`、`side`、`phase` 分层报告。
- **基线 / Baselines**：同 T01，加 `masked_bc` / `listnet_hero_id` 等研究替身（均标注 surrogate）。
- **可用状态 / Status**：协议就绪；数据发布 `TBD / 需确认`。Top-3 命中不等于阵容更强。

### 4.3 T03 完整全局 BP 推演 / Full Global-BP Rollout — Public

- **定义 / Definition**：从空局面出发自回归推演整局全部 BP 手（5-Ban 模板 20 手；4-Ban 模板为历史口径），逐步与真实动作对齐。
- **输入 / Output**：起始局面 + 版本规则；输出逐手排序与完整序列。
- **指标 / Metrics**：主指标仍为逐手 Top-1/Top-3 与教练动作一致率；诊断指标为序列完全匹配率、前缀一致率、**非法动作数（必须为 0）**、候选覆盖率。禁止用终局阵容胜率作为主指标。
- **数据切分 / Split**：按系列赛整体留出（同系列赛不可跨 split），时间留出优先。
- **基线 / Baselines**：`uniform_legal`、`meta_prior`、`recent_window_prior`、`coach_imitation_surrogate`。
- **可用状态 / Status**：协议就绪；数据发布 `TBD / 需确认`。逐手一致率高不推出整局决策更优。

### 4.4 T04 跨版本泛化 / Cross-Version Generalisation — Public

- **定义 / Definition**：在更早 patch/赛季训练，在更晚 patch/赛季测试；检验版本漂移下的行为保真度。
- **输入 / Output**：带版本边界（英雄上线/重做、Ban 数从 4→5 的时点）的决策点；输出同 T01/T02。
- **指标 / Metrics**：按时间桶的 Top-1/Top-3 及相对同版本训练的衰减 Δ；报告每个桶的样本数与 CI。胜负 AUC 的同 patch → 跨 patch 衰减（0.55–0.73 → 0.46–0.55；跨年 0.61–0.71 → 0.49–0.51）仅作背景，**不是本任务分数**。
- **数据切分 / Split**：严格 forward 时间链（train 全部早于 test）；不得让同一版本同时进入训练与测试；as-of meta 禁止用最终快照。
- **基线 / Baselines**：全局 as-of `meta_prior`（跨版本不动）、`recent_window_prior`。
- **可用状态 / Status**：协议就绪；数据发布 `TBD / 需确认`。版本边界元数据不完整时标注 `TBD / 需确认`，不得自行推断。

### 4.5 T05 跨战队泛化 / Cross-Team Generalisation — Public

- **定义 / Definition**：在部分战队/赛事训练，在未见战队/赛事测试；检验“群体语法”能否迁移到新队伍。
- **输入 / Output**：带 `team_id` / `league_id` 的决策点；输出同 T01/T02。
- **指标 / Metrics**：Top-1/Top-3 的 mean-group 与 **worst-group**，配对差按战队/赛事聚类 bootstrap。已知 `team_conditional_prior` 相对全局先验 ΔTop-3 = −2.26pp CI [−4.70, +0.03]，是无增益基线证据。
- **数据切分 / Split**：战队级 LOTO 与赛事级 LOTO（8 赛事：6 训练 + 1 验证 + 1 测试）；验证赛事取测试赛事时间上的前一个；禁止同一赛事两半同时入训/测。
- **基线 / Baselines**：`meta_prior`、`recent_window_prior`、`team_conditional_prior`、`team_conditional_recent`。
- **可用状态 / Status**：协议就绪；数据发布 `TBD / 需确认`。战队身份仅用于切分与分层，不用于胜率宣称。

### 4.6 T06 教练风格识别 / Coach-Style Identification — Restricted

- **定义 / Definition**：在给定教练身份标签下，检验 BP 行为是否存在稳定、可区分的“个体风格”，或模型能否识别教练身份/风格倾向。
- **输入 / Output**：决策序列 + 外部教练身份映射（`coach_tenures.csv`，176 行/41 教练，`confidence=medium`，双方覆盖 78.7%）；输出身份/风格判别或条件化策略。
- **指标 / Metrics**：身份判别的平衡准确率 / macro-F1，教练条件化先验相对全局先验的 Top-1 与 NLL 差；按教练聚类 bootstrap。必须有负结果对照：教练内前后半段英雄池 JS²=0.1069 **大于**教练间 0.0875；等样本熵信噪比≈1；教练固定效应使样本外胜负 AUC 0.5965 → 0.5797；教练蒸馏跨时间相关 0.236、教练 LOTO 0/25 为正。
- **数据切分 / Split**：按时段与教练同时留出；标签只在服务器内可见；不得把标签下发到公开数据包。
- **基线 / Baselines**：全局先验、队伍条件化先验、教练条件化先验。
- **可用状态 / Status**：**受限评估服务器，不是公开数据任务**。身份标签来自外部整理，置信度 medium，涉及可得性与隐私限制；标签下发会造成训练泄漏。结果表述上限为“公开 BP 行为中没有稳定教练指纹”，不得表述为“教练风格可用于提升胜率”。

### 4.7 T07 阵容价值评估 / Lineup Value Estimation — Open Problem (non-scored)

- **定义 / Definition**：给完整阵容打分，期望排序与真实“阵容质量”一致。
- **为何不能做排行榜 / Why no leaderboard**：没有可信独立胜负标签。仓库全部证据指向弱或伪信号：KPL 完整集成 AUC 0.608 ≈ Elo-only 0.615、纯 Pick 0.486；Elo 时间外基线 0.596，加英雄质量仅 0.605，其余特征不涨；大盘阵容结构 AUC 0.5107 [0.4875, 0.5348]（16 种口径全在 0.481–0.523，CI 跨 0.5）；价值可信度闸门 NO-GO（ΔR² / partial_r / 聚类 CI / shuffle CI / 折数五门槛全未过，固定集 188 局/56 大场）。区间汇总：**AUC≈0.51–0.61**，且高位基本由队伍实力或泄漏解释（91m lag=0 曾给 AUC 0.808，lag≥2 后消失）。
- **允许形式 / Allowed form**：注册负结果与仪器自检（聚类 bootstrap、标签打乱对照、变分缩减上界），不排名、不发布分数榜。任何新标签必须先通过独立盲评或反事实验证再议。
- **可用状态 / Status**：非计分开放问题；`TBD / 需确认`（需可信标签才可能升级）。

### 4.8 T08 未见组合发现 / Unseen-Combination Discovery — Open Problem (non-scored)

- **定义 / Definition**：在时间留出下，从固定全英雄池中预测“下一个会被发明并进入职业赛”的英雄组合。
- **为何不能做排行榜 / Why no leaderboard**：固定 133 英雄池（约 2,700 个未见组合）+ 时间留出下，规则能力分、LLM affordance、人气与三者融合的 **recall@5 全为 0**（CI [0, 0.33]，小样本不显著）；早期融合增益在时间留出一崩到底（TEST 比人气基线还差 234 名）；机制分随 KB 漂移（TRAIN 698 → TEST 1338）。没有命中就没有可排序的信号，任何名次都是噪声。
- **允许形式 / Allowed form**：记录负结果与候选生成协议，不作计分任务；若未来出现独立“实验室组合价值”标签，须重新预注册。
- **可用状态 / Status**：非计分开放问题；结论已足够强，除非有新标签源，否则不重启。

### 4.9 T09 系列赛资源分配 / Series Resource Allocation — Open Problem (non-scored)

- **定义 / Definition**：在 BO7 中决定“把哪些英雄留到后局”，期望提升系列赛胜率。
- **为何不能做排行榜 / Why no leaderboard**：缺少可信单局 $p_g$ 与独立结果标签。dev5 用严格 as-of 强度跑全量 **2,396 系列 / 7,289 局**：β=+0.0064 [97.5% CI −0.0063, +0.0186]，安慰剂 / wild bootstrap / 前后半均不支持，方差缩减规格上界仍 0.0187 → **可排除 ≥1.86pp/SD 的效应**，小于该界无分辨力。原有 +0.0308/SD 是 91m 快照回写泄漏，已撤回。comfort-aware 模拟器 AUC 0.6084 → 0.6081；aware vs greedy 系列赛胜率 50.0% [43.2, 57.3]。
- **允许形式 / Allowed form**：固定 $p$ 的反事实场景与描述性资源视图，明确标注 proxy payoff；不排名、不宣称胜率收益。
- **可用状态 / Status**：非计分开放问题；结论为“有界负结果”，不因换口径重启。

### 4.10 T10 职业→大盘迁移 / Pro-to-Mass Transfer — Public

- **定义 / Definition**：把职业 BP 学到的先验/策略迁移到高峰赛/排位大盘，并在大盘实际动作上评估保真度。
- **输入 / Output**：大盘逐手 BP 前缀 + as-of 元信息；输出合法英雄排序。
- **指标 / Metrics**：目标分布的 Top-1/Top-3（对实际玩家动作）；诊断用校准与分层。峰赛外部窗口参考：D8 架构 Top-1 10.49%（在窗）、9.04%（外窗，训练仅 624 局）、扩训练至 2,978 局回到 10.26%，前缀信息上界约 10–12%——这些是峰赛行为保真度，**不是胜率**。
- **数据切分 / Split**：严格时间留出（peak 10-18→11-10；fresh 11-11→11-19），职业侧训练必须早于大盘侧测试；禁止同窗口互用。
- **基线 / Baselines**：大盘 as-of `meta_prior`、职业迁移 `meta_prior`、`recent_window_prior`；镜像/重复 ban 等异常需单独审计。
- **可用状态 / Status**：协议就绪；峰赛原始数据在私有存储，**公开榜单只能使用获得授权的聚合/派生包，发布状态 `TBD / 需确认`**。禁止胜率迁移宣称：2000–2500 的 draft→胜负 test AUC 0.578，迁到 KPL 10 月仅 0.493；巅峰 1350+ 与职业 Pick 率 Spearman −0.007。

---

## 5. 统一评价规则 / Common Evaluation Rules

所有计分任务必须同时满足 / All scored tasks must satisfy:

1. **严格时间留出 / Strict temporal holdout**：训练 < 验证 < 测试，按比赛日期；验证取训练末段系列赛；不得随机打散同一系列赛的局。
2. **LOTO 赛事留出 / League-out-of-turnout**：8 赛事折（6 训练 + 1 验证 + 1 测试），验证赛事取测试赛事时间上的前一个；任何赛事不得同时出现在训练与测试；部署相关结论另跑 forward-chain。
3. **as-of meta**：所有 pick/ban 频率、胜率先验、榜单特征按决策日之前的观测计算；91m 类快照必须 **≥2 天 lag**（lag=0 时 AUC 0.808 的假信号，lag≥1 掉到 0.497；全局 vs as-of 漂移 4.56/5.69pp）；记录 `feature_watermark` 与 `base_lag_days`。
4. **Point-in-time 选手池 / 阵容映射**：按决策当日有效的队伍/选手阵容重建；不可用未来阵容回填；缺失记为 unknown 而非零或未来值；ban 头 20 维玩家池特征必须来自当时的外部归档，否则该臂 `pending_reproduction`。
5. **配对 bootstrap / Paired clustered bootstrap**：在同一批决策上计算 config − baseline 的配对差；bootstrap 按聚类单位重采样（决策点/局/系列赛；LOTO 按赛事；价值检验按 `match_id`），5,000 次，报告 95% CI；不按单决策独立重采样。
6. **多 seed / Multi-seed**：主结果 ≥2 seed（42/43），阈值附近或部署前必须 4 seed（42/43/44/45）复核；固定 step 预算与早停规则，先写判定再看结果。
7. **稳健性判定 / Robustness rule**：配对差 CI 下界 > 0 且预设折数规则通过（如 ≥6/8 折或 ≥4/5 cutoff）才算稳健；worst-group 护栏（总体下降 ≤1pp）；CI 跨 0 一律记 `no_evidence`。
8. **多重比较校正 / Multiple-comparison correction**：跨配置×相位×指标的比较必须报告全集并做 Bonferroni/Holm 或预注册的单侧 97.5% CI 阈值（例：4 配置 × 2 相位 = 8 次比较；dev5 用 97.5% 上界给出 1.86pp 排除界）；禁止只报最好的一个。
9. **同赛事禁令 / Same-league prohibition**：禁止用同一赛事训练与测试；禁止把 in-sample 边缘集与纯 OOS 集混算或互相换算（845 与 1,203 是两个不同盲测集）。
10. **教练一致率禁令 / Coach-agreement prohibition**：禁止把 coach agreement / Top-k 命中写成 win-rate 证据；禁止用代理收益（meta 胜率、ILP 描述系数、模拟器分数）宣称真实对局收益。
11. **候选池口径 / Candidate pool**：必须记录池定义（例如 Top-15 union 受限池 ≠ 全池），并同时报告 `candidate_coverage`；绝对值跨池不可比。
12. **训练有效性 / Training validity**：checkpoint metadata 缺训练时窗/语料口径时标 `unknown`，结果挂 `pending_reproduction`，不进入榜单。

---

## 6. 防泄漏规范 / Leakage Controls

- **同期快照回写**：91m 日胜率/热度快照含当日赛果；作为 as-of 特征必须滞后 ≥2 天，并记录 `enactment_buffer_days`（lag=0 曾给 AUC 0.79/0.808，修正后回到 0.596/0.497）。
- **全局统计穿越**：全局 pick/ban rate 与 as-of 版本相差 4.56/5.69pp；频率先验禁止用全量 9,857 局计算后再切分。
- **集合 ≠ 顺序**：`prematch_games_raw.jsonl` 只有 Ban/Pick 集合，同队连选块内顺序不可辨识；顺序真值只能来自官方 `bp_list`，不可从集合自行“重构”后当真值。
- **方向口径**：`*1/*2` 是 team1/team2，`y` 是 team1 是否赢；翻成 camp/蓝方口径必须同时翻 picks 与 y，否则 AUC 掉到 0.50 纯噪声。
- **point-in-time 身份**：教练/选手/队伍身份按 `valid_from`/`valid_to` 或当日名单映射；不得用赛季末名单回填。
- **版本与重做**：英雄重做/上线日期必须作为版本边界；静态口径下 7,407 局标记重做，主结论隔离或按 revision map 重建。
- **负对照**：标签打乱（强弱队 Q1 AUC 0.517 vs 置换 0.499）、安慰剂特征（峰赛无符号分数 AUC 0.514）必须随主结果并列报告。
- **双报告**：matched/full-valid 两套口径并列；受限池与全池并列；`data_version` / `table_data_version` / `contract_version` / `feature_watermark` 必须写进 manifest。
- **隔离运行**：评测时禁用网络与外部数据源更新；使用冻结的 golden 数据与固定 hash。

---

## 7. 提交与复现 / Submission and Reproduction

> **当前没有上线排行榜；以下为 v0 设计，不表示已开放提交。**
> **No leaderboard is live; the following is a v0 design, not an open submission call.**

### 7.1 提交清单 / Submission manifest（建议字段 / proposed fields）

`protocol_version`, `task_id`, `track`, `model_id`, `code_commit`, `config_hash`, `seeds`, `data_version`, `table_data_version`, `contract_version`, `base_lag_days`, `enactment_buffer_days`, `feature_watermark`, `as_of_date`, `train_cutoff`, `candidate_pool_definition`, `training_validity`, `candidate_coverage`, `split_id`, `hardware`, `runtime_seconds`, `asset_licenses`。

缺字段 → `pending_reproduction`，不产生分数。
Missing fields yield `pending_reproduction`, not a score.

### 7.2 逐决策输出 / Per-decision output

`decision_id`, `series_id`, `league_id`, `game_index`, `side`, `phase`, `hand_index`, `candidate_list`, `scores`, `rank_top3`, `top1_hit`, `top3_hit`, `legal_mask_violations`, `latency_ms`。文件命名带时间戳，已存在报告不得覆盖。

### 7.3 评测服务器 / Evaluation server（受限层与任何隐藏标签任务）

- 提交代码/容器与固定依赖，标签留在服务器；只返回聚合指标与 CI，不返回逐标签反馈，避免通过查询反推标签。
- 记录查询日志、耗时与配额；同一提交在冻结数据上重跑应逐位一致。
- T06 的教练身份标签仅在服务器内参与评分；公开包不含标签。
- 公开层在数据包完成授权与发布前也建议走同一服务器，避免数据再分发风险；是否采用 `TBD / 需确认`。

### 7.4 复现步骤 / Reproduction

1. 固定代码 commit、协议版本与环境（隔离 Python、无网络、固定 seed）。
2. 由脚本重建派生数据；外部源文件通过环境变量指向授权目录（路径不入库）。
3. 校验 golden 数据 hash、候选池定义与 lag 元信息。
4. 先跑基线，再跑对照；输出多 seed 均值与配对聚类 bootstrap CI。
5. 同时生成 matched/full-valid 与受限池/全池两套结果；任何结论必须写明口径。

---

## 8. 版本与许可 / Versioning and Licensing

- **版本 / Version**：本文件为 v0 草案；分数、数据切分或指标变更须升主版本并给出迁移说明；补丁版本仅修正表述。
- **DOI**：计划在 Zenodo 建立 concept DOI（协议+代码+提交 schema）与逐版本 DOI；数据若获授权可单独建档。**尚未创建任何 DOI，TBD / 需确认。**
- **许可 / Licences**：代码、文档与派生数据的许可类型 `TBD / 需确认`，取决于上游授权；不得默认对外再分发。
- **外部数据**：`prematch_games_raw.jsonl`、官方 `bp_list`、`coach_tenures.csv` 为外部项目只读引用；王者营地 H5 榜单仅保留来源与抓取时间，不重新分发原始数据；巅峰赛 2100–2500 与个人战绩属私有/需登录数据，**永不进入公开包**。
- **署名 / Attribution**：引用仓库内报告与预注册文件时保留相对路径；不复制私有数据内容。

---

## 9. 路线图 / Roadmap（v0 最小可用版本）

> 全部阶段均为计划，**未上线 / not live**。

| 阶段 / Phase | 内容 / Scope | 门槛 / Gate |
|---|---|---|
| **P0（现在）** | 发布本协议 v0；公开证据索引与负结果清单；不发布数据、不开放提交 | 协议经仓库内报告逐条核对（本文 §10） |
| **P1（首批计分）** | T01 / T02 / T03 协议 + 基线：`uniform_legal`、`meta_prior`、`recent_window_prior`、`coach_imitation_surrogate`、`masked_bc`/`listnet_hero_id`（surrogate）；v29np 维持 `pending_reproduction` | 公开数据包授权与许可确认（当前 `TBD / 需确认`）；golden 数据 hash 冻结；服务器或受控数据分发方案定稿 |
| **P2（稳健性）** | T04 / T05 / T10 加入严格时间链、赛事/战队 LOTO、forward-chain 与分层报告 | 4 seed 复核；多重比较校正；worst-group 护栏；峰赛授权状态确认 |
| **P3（受限）** | T06 评估服务器：隐藏教练标签、容器提交、聚合返回 | 标签使用授权与隐私审查；负结果对照必须同时展示 |
| **P4（开放问题）** | T07 / T08 / T09 维持非计分，发布注册负结果与更新条件 | 只有出现可信独立标签并通过新预注册才允许升级为计分任务 |
| **发布动作 / Release** | Zenodo concept/version DOI、提交 schema、评估镜像、许可文本 | 全部 `TBD / 需确认`；完成前不得宣称数据集或排行榜已上线 |

### 9.1 P1 内部基线进度 / P1 internal baseline status

**T01 / T02 / T03 的内部基线均已跑通**:`scripts/run_hokdraftbench_deep.py` 在现有 CPU harness
(`src/kplbp/bench`) 上对齐本协议的时间留出、as-of lag ≥ 2 天、4 seed、按 series 聚类
bootstrap 与多重比较校正口径,产出逐次 JSON manifest、per-decision CSV、per-game CSV 与汇总报告:
[T01/T02 基线报告](HoKDraftBench_v0_baselines.md);
[T01–T03 + P2 深度报告](HoKDraftBench_v0_deep.md)。

- 四个基线:`uniform_legal`、`meta_prior`、`recent_window_prior`、
  `coach_imitation_surrogate`(**非部署 selector**)。
- **T03 为真正的自回归整局 rollout**(`--horizon full_series`,free-running,
  每手用模型自己产生的局面)而非 teacher-forcing;序列级诊断包含完全匹配率、前缀长度、
  非法动作数(必须为 0)、非法概率质量、候选覆盖率与 off-policy 比例。
- T01/T02/T03 全部为 **4 seed (42/43/44/45)**、`--sample 0` 全手数、5000 次聚类 bootstrap;
  配对差同时报告 Holm 多重比较判定。
- P2 的 T04 跨版本、T05 跨联赛 LOTO、T10 职业→大盘迁移亦在同一 harness 下产出
  (见深度报告),但数据授权状态仍为 `TBD / 需确认`。
- 深度扩展:37 算法全谱系对照、泄漏/as-of 消融、T03 复利误差分解、学习类 surrogate rollout
  分别见 [算法谱系](HoKDraftBench_v0_spectrum.md)、[消融](HoKDraftBench_v0_ablation.md)、
  [复利误差](HoKDraftBench_v0_compounding.md)、[学习替身](HoKDraftBench_v0_learned_rollout.md);
  golden hash 快照与提交 manifest 校验器已落地(`reports/hokdraftbench_v0/golden_hashes.json`、
  `scripts/validate_hokdraftbench_submission.py`),缺字段 → `pending_reproduction`。
- 进一步仪器自检:真顺序 2026-11 forward 语料上的 T03([forward](HoKDraftBench_v0_forward.md),
  `order_source=true_bp_list_forward`,无重建伪影)、全 37 算法未来数据不变性审计
  ([审计](HoKDraftBench_v0_future_invariance.md),0/37 标记)、聚类配对检验功效/MDE
  ([功效](HoKDraftBench_v0_power.md))、T06 受限层服务器模拟与 T07/T08/T09 非计分闸门
  ([受限/开放](HoKDraftBench_v0_restricted_open.md));
  T03 序列指标聚类 CI 与 bootstrap 方法学对照([CI](HoKDraftBench_v0_sequence_ci.md))、
  T10 peak 异常审计([异常](HoKDraftBench_v0_peak_anomalies.md))、
  窗口稳健性([窗口](HoKDraftBench_v0_window_robust.md))与 lag 连续谱([lag](HoKDraftBench_v0_lag_spectrum.md))。
- 结果仅为**内部行为保真度基线**;不代表公开数据集已发布、排行榜已上线或许可已确认。
  序列完全匹配率对全部基线为 0 是**负结果**,不得包装为正向发现。

Internal T01/T02/T03 baselines are available via the linked reports. T03 is a true
free-running autoregressive rollout with protocol §4.3 sequence diagnostics; all
P1 tasks use 4 seeds and clustered bootstrap. Numbers are behavioural-fidelity only;
no dataset release, leaderboard or licence has been granted.

---

## 10. 证据索引 / Evidence Index

所有数字均来自仓库现有报告；下列为相对路径 / All numbers trace to existing in-repo reports (relative paths):

- 数据规模与规则：`reports/data_audit.md`；`README.md` §5.1–5.3；`.gitignore`。
- BO7 盲测 845：`reports/bo7_blind_oos.md`；`docs/figures/bo7_sequence_accuracy.png`；`docs/rolling_eval_protocol.md`。
- 顶层行为结论与信息上限：`reports/experiment_results.md`；`reports/win_signal_decomposition.md`；`docs/agent_v29_wide_pool.md`；`reports/research_conclusions_202611.md`。
- 跨版本：`reports/bp_formula_evolution.md`；`reports/bp_formula_deep.md`；`reports/version_integrity/audit.md`。
- 战队/赛事留出与判定规则：`docs/selector_loto_protocol.md`；`docs/offline_eval_battery_prereg.md`；`docs/bench_harness.md`。
- 教练标签与负结果：`reports/coach_moe_real.md`；`reports/coach_moe_feasibility.md`；`reports/style_moe.md`；`reports/coach_distill.md`。
- 阵容价值：`reports/outcome_full_metrics.json`（AUC 0.6079）；`docs/value_credibility_protocol.md`（NO-GO）；`dapan_bp/reports/D1_negative.md`（0.5107）；`docs/v12_draft_value.md`。
- 未见组合：`docs/invention_pilot.md`（recall@5=0）；`docs/peak_combo_value.md`（0.5362 vs 0.5361）。
- 资源分配：`reports/dev5_resource_value.md`；`docs/dev5_resource_value_prereg.md`；`reports/series_counterfactual.md`；`reports/series_value_dp.md`。
- 大盘与迁移：`dapan_bp/reports/SYNTHESIS_FINAL.md`、`D13_report.md`、`D22_signal_anatomy.md`；`docs/camp_data_audit.md`；`docs/data_sources.md`。
- 泄漏与 91m lag：`reports/leak_audit.md`；`docs/rolling_eval_protocol.md`。
