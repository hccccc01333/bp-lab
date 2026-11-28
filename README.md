# draft-atlas

**Honor of Kings Ban/Pick Research Atlas · 王者荣耀 Ban/Pick 研究图谱**

两条独立研究线:**KPL 职业赛事 BP** 与 **巅峰赛 / 排位大盘 BP**;数据、尺子与结论互不混用。

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.10%2B-blue)

[中文](#toc-4) · [English](#toc-16) · [大盘研究](#toc_part2) · [项目导航](#toc_appendix)

> **一句话 / TL;DR**
> 中文：模仿教练的轨道已经可用并部署；“应然”轨道（价值、搜索、优化、OPE）在现有数据下全部没有正向证据。瓶颈是**可信价值评估**，不是模型容量或搜索算法。连“预测下一个被发明的组合”也失败——机制互补在固定全池 + 时间留出下 recall@5=0，公开 BP 数据里没有可用的发明信号。
> EN: The imitation track works and is deployed; the “ought” track (value, search, optimization, OPE) has no positive evidence under current data. The bottleneck is **credible value estimation**, not model capacity or search algorithms. Even “predicting the next invented combo” fails — mechanism complementarity scores recall@5=0 under a fixed full pool with a temporal holdout; public BP data carries no usable invention signal.

---

## 目录 / Table of Contents

**总览 / Overview**

[两大研究方向](#toc-1) · [最好模型与准确率](#toc-2) · [图集 / Visual Overview](#toc-3)

**中文版 / Chinese**

[中文版](#toc-4) · [0.0 最新进展](#toc-5) · [0. 当前状态](#toc-6) · [1. 研究范式](#toc-7) · [2. 证据账本](#toc-8)
[3. 价值闸门](#toc-9) · [4. 系统架构](#toc-10) · [5. 数据](#toc-11) · [6. 环境与模型](#toc-12) · [7. 实验复现](#toc-13)
[8. 仓库结构](#toc-14) · [9. 研究边界](#toc-15)

**English Version**

[English Version](#toc-16) · [0. Current Status](#toc-17) · [1. Paradigm](#toc-18)
[2. Evidence Ledger](#toc-19) · [3. Value Gate](#toc-20) · [4. Architecture](#toc-21) · [5. Data](#toc-22)
[6. Environment](#toc-23) · [7. Reproduction](#toc-24) · [8. Layout](#toc-25) · [9. Boundaries](#toc-26)

**附录 / Appendix**

[第三方与授权](#toc-27) · [项目导航](#toc-34)

**第二部分 · 大盘 BP / Part II**

[第二部分 · 大盘 BP 研究](#toc-28) · [II.0 定位](#toc-29) · [II.1 BP 顺序](#toc-30) · [II.2 数据资产](#toc-31)
[II.3 研究问题](#toc-32) · [II.4 进度](#toc-33) · [II.5 可视化](#toc-35)

---

<a id="toc-1"></a>

## 两大研究方向 / Two Research Tracks

> 本仓库承载**两条相互独立**的 BP 研究线：第一部分面向 KPL 职业赛事，第二部分面向巅峰赛 / 排位的大盘玩家。
> 两者数据口径、评估尺子与结论均**不混用**。本仓库只做研究；面向普通玩家的产品在另一个项目包装。

![两大研究方向：KPL 赛事 BP 研究与大盘 BP 研究分栏](docs/figures/two_tracks_divider.svg)

| | **第一部分 · KPL 赛事 BP 研究** | **第二部分 · 大盘 BP 研究** |
|---|---|---|
| 对象 | KPL 职业赛事（9,857 局 + BO7 全局 BP） | 巅峰赛 / 排位，普通玩家的 BP |
| 核心问题 | 能否模仿教练？能否做可信的"应然"价值评估？ | 大盘 BP 规律：阵容价值、组合克制、迁移性 |
| 数据 | 官方 bp_list 逐手真值 + 91m 日榜 + 选手池 | 巅峰对局 BP + 大盘榜单 + 官网关系 + KPL 战术知识 |
| 尺子 | 教练动作一致率 Top-1/Top-3 + 预注册闸门 | 见 [大盘研究计划](docs/dapan_bp_research_plan.md) 的 D1–D6 |
| 状态 | 模仿已部署；应然轨道 NO-GO（负结果账本） | 研究计划已定，按 D6 → D3 → D1 → D3.4 推进 |
| 入口 | 下方[中文版](#toc-4) / [English](#toc-16) | 文末[第二部分](#toc_part2) · [可视化](#toc-35) |

---

<a id="toc-2"></a>

## 当前最好模型与准确率 / Best Model & Accuracy

> ⚠️ **口径先行**：本项目**没有可信的胜率模型**，因此这里的“准确率”**不是预测比赛胜负的准确率**，
> 而是 **模型推荐与职业教练实际 Ban/Pick 决策的一致率（Top-1 / Top-3 agreement）**——
> 衡量“像不像教练”，而非“能不能赢”。项目结论明确禁止把它表述为胜率提升，见 [0.3 表述边界](#03-表述边界)。
>
> ⚠️ Note: there is **no credible win-rate model**; “accuracy” here means **agreement with coaches'
> actual Ban/Pick decisions (Top-1/Top-3)** — how well the model imitates coaches, **not** win rate.

**当前最好 / 唯一部署模型 · Best (and only deployed) model**：冻结选择器 **v29np**（serve path）
- **Ban** head: `selector_v29_ens_ban.pt` — candidate self-attention + wide pool + role composition, 8-seed ensemble
- **Pick** head: `selector_v29np_ens_pick.pt` — masked-listwise MLP + wide pool + composition, no player dims, 8-seed ensemble
- 任务 / Task：给定 BP 状态，预测教练下一个选/禁的英雄（候选池 Top-15 union）· given a draft state, predict the coach's next ban/pick hero

**总体一致率 · Overall agreement（Top-3，越高越好 / higher is better）**：

| 评估集 / Eval set | Ban | Pick | 合计 / Overall | 出处 / Source |
|---|---:|---:|---:|---|
| 2026-10 留出 / holdout（1,650×2 决策） | 52.85% | 47.27% | **50.06%** | [reports/selector_v30_role_fix.md](reports/selector_v30_role_fix.md) |
| 11 月 forward（620 决策，selector-only） | 38.86% | 38.19% | **38.53%** | `reports/forward_selector_nov_v29{,_np}.json`（行级实算 / row-level） |

> 口径：此处为 **selector-only**（纯模型推荐）；serve 全路径（base 模型 logits 融合）的 11 月合计为 45.23%，见 [DEPLOYMENT.md](docs/DEPLOYMENT.md)——两者不可混用。
> These are **selector-only**; the full serve path (with base-logit blending) reports 45.23% for November — different metric, see [DEPLOYMENT.md](docs/DEPLOYMENT.md).

**按赛制分层 · By series format（BO3 / BO5 / BO7）— 11 月 forward 行级实算 / row-level**：

| 赛制 / Format | 决策数 / n | Top-1 | Top-3 | 说明 / Note |
|---|---:|---:|---:|---|
| BO3 | — | — | — | **部署时窗（2025-26）已无 BO3**：全库 197 场 BO3 均在 2024 及以前；无评估样本 / none in deployment window |
| BO5 | — | — | — | 常规赛主力赛制，但 **11 月 forward 集无行级预测数据**（该 forward 仅覆盖总决赛期 8 场 BO7）；10 月留出未导出逐决策 bo，故无可信 BO5 分层数字 / no row-level data |
| **BO7** | 252 | 16.3% | **36.5%** | 唯一可实算分层：ban 41.5%（n=130）、pick 31.1%（n=122）。季后赛/总决赛期，含第 7 局盲选 / playoffs, includes game-7 blind pick |

> BO 分层的样本来自 11 月 forward 行级预测（`match` 关联 `series.parquet` 的 `bo` 字段），
> 仅 252/620 行可匹配（其余为归档截止后的 11 月新比赛，无 bo 记录）。
> 复现：`series.parquet`（bo 字段）∪ `forward_selector_nov_v29.json` + `forward_selector_nov_v29np.json` 行级连接。
> 若要完整的 BO5（及历史 BO3）分层，需在 10 月留出集上重跑并导出逐决策预测——当前未做，不填估计值。
>
> BO-stratified numbers come from joining 11 月 forward row-level predictions to `series.parquet.bo`;
> only 252/620 rows match (the rest are post-cutoff November matches with no bo record).
> A full BO5 (and historical BO3) breakdown needs a 10 月 holdout re-run with row-level exports — not done, no estimates filled in.

### 完整 BO7 BP 预测准确率 · Full-BO7 BP Prediction Accuracy

用无策 BP D4.0（[wucebp.top](https://wucebp.top)，网页接口 `/api/ai/decide`）做**同局面盲测**：
重放完整 BO7 系列赛（多局、跨局 Fearless 累积已用英雄），逐手在相同状态下对比当前部署的 v29np
与无策的推荐，指标为**与教练实际 BP 决策的一致率**（Top-1/Top-3）。

**主结果 = 纯 OOS**（2026-11 总决赛期，selector OOS 边界之后）：
8 场 BO7、44 局、845 有效决策。详见 [reports/bo7_blind_oos.md](reports/bo7_blind_oos.md)。

| 完整 BO7 全局 BP（OOS） | 整体 Top-1 | 整体 Top-3 | Ban Top-3 | Pick Top-3 | g1 Top-3 | g2-7 Top-3 |
|---|---:|---:|---:|---:|---:|---:|
| 无策 D4.0 | 14.1% | 23.6% | 22.6% | 24.5% | 32.3% | 21.5% |
| **ours v29np（当前部署）** | **16.3%** | **35.6%** | **36.7%** | **34.5%** | **41.1%** | **34.4%** |
| 差（ours − D4.0） | +2.2pp | **+12.1pp** | +14.1pp | +10.0pp | +8.8pp | +12.9pp |

![完整 BO7 全局 BP 预测准确率对比：v29np vs 无策 D4.0（纯 OOS）](docs/figures/bo7_bp_accuracy.svg)

配对 bootstrap（整体 Top-3，ours − D4.0）：`+12.07pp, 95% CI [+8.64, +15.62]`，不跨 0。
**结论：在纯 OOS 完整 BO7 全局 BP 下，当前部署模型仍显著领先无策 D4.0**，优势在跨局后期（g2-7 +12.9pp）
同样成立。这是项目“模仿教练”轨道的**首个纯 OOS 完整系列赛证据**。

**稳健性对照**：10 月 in-sample 边缘轮（[报告](reports/bo7_blind_20261119.md)，11 场/1138 决策）得
v29np 36.9% vs 无策 22.2%（+14.7pp, CI [+11.5,+17.8]）——与 OOS 的 +12.1pp 方向一致、量级接近，
说明领先不是训练时窗过拟合；绝对值略降是符合预期的泛化 gap。
更早两轮供参照：11-10 旧盲测（[报告](reports/wuce_pilot_20261110.md)，v9/v12 整体打平）、
11-19 单局盲测（[报告](reports/wuce_reblind_20261119.md)，v29np 首 BP 44.8% vs 33.2%）——
旧结论只对当时模型/设定成立。

> 口径限制：① 指标是“与教练动作一致率”，**不是胜率，不是“AI 打败教练”**；Top-1 差很小（+2.2pp），
> 优势主要在 Top-3 覆盖。② OOS 用 11 月比赛（归档截止后、selector OOS 边界后），双方都只推理，对比公平。
> ③ 35.6% 与上方 11 月 forward 的 38.53%（selector-only，不同状态口径）、单局盲测 44.8% 评估集不同，**不可混比**。
> ④ 无策接口黑盒；我方用 unknown-player embedding；845 有效决策（35 手教练动作因引擎规则判非法、双方候选均不含而剔除）。
>
> Note: agreement-with-coaches, not win rate. Pure-OOS full-BO7: v29np 35.6% Top-3 vs Wuce D4.0 23.6%
> (+12.1pp, CI [+8.6,+15.6]), consistent with the in-sample +14.7pp. Nov matches (OOS, both inference
> only). Not comparable to 38.53% Nov-forward or 44.8% game-1-only numbers. See reports.

---

<a id="toc-3"></a>

## 图集 / Visual Overview

### 系统全景 · System Overview

![系统全景：已部署轨道与研究分支](docs/figures/overview.svg)

### 证据地图 · Evidence Map

![证据地图：可确认、线索、已关闭](docs/figures/evidence_map.svg)

### 研究路线 · Research Timeline

![研究路线：从规则工程到价值闸门](docs/figures/timeline.svg)

### 研究范式 · Research Paradigm

![研究范式：从能学吗到该信吗](docs/figures/research_paradigm.svg)

### 数据图集 · Data Figures

**数据体量 / Volume by year and format**

![数据体量：按年份与赛制](docs/figures/data_volume_by_year.svg)

**数据资产量级 / Scale of data assets**

![数据资产量级：对数刻度](docs/figures/data_scale.svg)

**LOTO 赛事切分 / Tournament-level splits**

![LOTO 8 赛事切分](docs/figures/data_loto_splits.svg)

**决策步可达 Top-1 / Reachable Top-1 by draft step**

![决策步可达 Top-1 区间](docs/figures/data_decision_ceiling.svg)

**数据质量快照 / Data quality snapshot**

![数据质量快照](docs/figures/data_quality_snapshot.svg)

### 科研指标图 · Research Metric Figures

**AUC 全景 / AUC landscape**

![胜负预测 AUC 与优化器诅咒](docs/figures/metric_auc_landscape.svg)

**Top-1 / Top-3 演进 / Expert agreement over versions**

![Top-1 与 Top-3 演进](docs/figures/metric_top13_progress.svg)

**配对增益森林图 / Paired deltas with 95% CI**

![配对增益与置信区间](docs/figures/metric_paired_deltas_forest.svg)

**价值闸门功效 / Gate power and sample size**

![价值闸门功效与样本量](docs/figures/metric_value_gate_power.svg)

**探索性搜索 B/C / Exploratory search results**

![探索性搜索 B/C 结果](docs/figures/metric_search_results.svg)

**OPE 不可行 / Why OPE fails**

![OPE 权重崩溃与 IPS 差值](docs/figures/metric_ope_infeasibility.svg)

**选择器校准 / Selector calibration**

![选择器校准](docs/figures/metric_selector_calibration.svg)

**跨局资源价值与检测线 / Resource value vs. MDE**

![跨局资源价值效应量](docs/figures/metric_resource_value.svg)

> ⚠️ **此图已按泄漏审计重绘**：原 `win_rate β=+0.0308` 来自 91m 快照泄漏，安全滞后 2 天后为 +0.0063 [−0.016,+0.027]（零效应）；灰色行保留原值仅作对照。以 [reports/dev1_summary.md](reports/dev1_summary.md) 与 [reports/leak_audit.md](reports/leak_audit.md) 为准。
>
> 以上图均由 [scripts/build_readme_data_figures.py](scripts/build_readme_data_figures.py) 从本地数据与已发表报告生成；文字已转为路径，避免中英文字体重叠与缺失。
> All figures above are generated by [scripts/build_readme_data_figures.py](scripts/build_readme_data_figures.py) from local data and published reports; glyphs are outlined to prevent font overlap or substitution.

### 研究结论图集 · Research Findings (2026-11)

> 科研风格 figure，由 [scripts/build_research_figures.py](scripts/build_research_figures.py) 生成；
> 完整结论见 [reports/research_conclusions_202611.md](reports/research_conclusions_202611.md)。

![研究结论总览：窗口效应、完整 selector 复核、MoE、教练蒸馏](docs/figures/research_summary_figure.png)

**图注 / Caption (中).** (a) 滚动 test 起点下，近期窗口相对全历史的英雄级 Top-1 增益（误差棒 = 按比赛聚类 bootstrap 95% CI）；(b) 完整 selector 中全历史训练相对部署短窗口的 Top-3 配对差；(c) MoE 的全局 / 硬路由专家 / oracle 分工 Top-1；(d) 各教练专属专家相对全局的 Top-1 差。

**Caption (EN).** (a) Hero-level Top-1 gain of recent window over full history across rolling test origins (error bars: match-clustered bootstrap 95% CI); (b) paired Top-3 delta of full-history vs deploy window in the full selector; (c) MoE global / hard-routed expert / oracle style Top-1; (d) per-coach expert-minus-global Top-1.

核心数据表（详见 [research_conclusions_202611.md](reports/research_conclusions_202611.md)）：

| 结论 | 关键数字 | 判定 |
|---|---|---|
| 91m 快照泄漏 | lag 0 AUC 0.808 → lag 1 **0.497** | 撤回 dev1 +0.0308、dev3 +3.03 |
| 旧赛事拖累英雄级 | 完整 selector 全历史 vs 短窗口：pick Top-3 **−2.85pp [−4.12,−1.58]**、ban Top-3 **−3.52pp [−4.91,−2.12]** | 正面：近期窗口更好 |
| MoE 专家 | 硬路由专家 0.321 < 全局 0.340 < oracle 0.381；门控 AUC 0.53~0.58 | 否定：门控信号不可学 |
| 教练蒸馏 | 14 教练 0 个显著为正，均值 −2.7pp；可蒸馏性跨时相关 0.236 | 否定 |

单图：[窗口效应](docs/figures/research_window_rolling.png) · [selector 复核](docs/figures/research_window_selector.png) · [MoE](docs/figures/research_moe_gap.png) · [教练蒸馏](docs/figures/research_coach_distill.png) · [泄漏审计](docs/figures/research_leak_audit.png)

---

<a id="toc-4"></a>

# 中文版

<a id="toc-5"></a>

## 0.0 最新进展（2026-11-28）

- **研究成果**:[总览技术报告大纲 + 33 条证据映射](docs/papers/beyond_imitation_outline.md)
  与 [HoKDraftBench v0 评测协议](docs/benchmark/HoKDraftBench_v0_protocol.md)。均为草案/内部结果,
  **不代表数据集已发布或排行榜已上线**。
- **Benchmark 闭环**:P1 = T01/T02/T03 四 seed 内部基线(T03 为真自回归整局 rollout,
  序列完全匹配率 0 为诚实负结果);P2 = T04 跨版本 / T05 跨联赛 LOTO / T10 职业→大盘迁移。
  含 37 算法全谱系、泄漏与 lag 消融、复利误差、未来数据不变性、功效/MDE、窗口稳健性与
  T10 peak 异常审计(发现并修复 1520 行多玩家视角重复上报)。入口:
  [深度评测报告](docs/benchmark/HoKDraftBench_v0_deep.md) 与 `scripts/run_hokdraftbench_deep.py`。
  golden hash 快照 `reports/hokdraftbench_v0/golden_hashes.json`,提交校验器
  `scripts/validate_hokdraftbench_submission.py`(缺字段 → `pending_reproduction`)。
  全部数字为行为保真度,不是胜率;数据授权状态 `TBD / 需确认`,**不开放提交、无排行榜**。
- **协作约定**:[AGENTS.md](AGENTS.md)——研究形成闭环后再推送,推送前确认,不再 force push。

### 0.0a 上一批扩展（2026-11-20，均无部署变更）

详见 [FINAL_WRAPUP.md](docs/FINAL_WRAPUP.md)：

1. **指数衰减 / patch 对齐窗口**：HL=14/30/60 天 Top-3 = 43.82/43.73/43.52%，
   全部显著低于硬截断 1 个月 44.97%；patch 对齐 06-25 起 44.76% 无差异。
   两项主对比均无正向证据 → 窗口红利已吃完，不改 checkpoint。
   [协议](docs/decay_patch_window_protocol.md) · [结果](reports/decay_patch_windows_results.md)
2. **裁判当尺子量化目标错配**：裁判 Top-1 与教练一致 21.94% vs selector 49.28%；
   selector 已选中教练时裁判仍换人 75.91%，替代英雄平均高 +0.1907 [+0.1454,+0.2419]。
   预注册三项判据两项过、相关系数符号预测错（事前负、实测 +0.1586）→ 按规则判
   `not_supported`，但两项主判据构成强描述性证据。
   [协议](docs/judge_as_ruler_protocol.md) · [结果](reports/judge_as_ruler_results.md)
3. **11 月 forward OOS 复验**：用 11 月 OOS 真实重建数据（8 大场/44 局/880 步）推理，
   M1 短窗 Top-3 29.09% vs 全历史 28.41%，Δ=+0.68pp，95% CI [−1.36,+2.95]pp
   → 方向正确但**未复验正向增益**（CI 下界<0）。协议
   [selector_forward_oos_protocol.md](docs/selector_forward_oos_protocol.md) ·
   结果 [selector_forward_oos_results.md](reports/selector_forward_oos_results.md)。

<a id="toc-6"></a>

## 0. 当前状态（先看这里）

### 0.1 部署权重（2026-11-18 回退后，唯一有效版本）

| 相位 | checkpoint | 说明 |
|---|---|---|
| ban | `runs/selector_v29_ens_ban.pt` | attention + 宽池 + 分路构成，**不含能力特征**（从 v31raw 回退） |
| pick | `runs/selector_v29np_ens_pick.pt` | masked-loss MLP + 宽池 + 构成，去玩家维度 |

> 仓库里**没有** `selector_v29np_ens_ban.pt`；“v29np”只用于 pick 头。
> 详情与回退核对见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。

```bash
python scripts/draft_server.py --port 8787 \
  --selector-ban runs/selector_v29_ens_ban.pt \
  --selector-pick runs/selector_v29np_ens_pick.pt
# http://127.0.0.1:8787
```

### 0.2 结论速查表

| 问题 | 结论 | 关键证据 |
|---|---|---|
| 历史 BP 能否训练可信“阵容 → 胜负”模拟器？ | **不能以当前样本**。校准好（ECE 0.015）但区分度弱（AUC 0.608 ≈ Elo-only 0.615）；系列赛 0.675 → 0.675，无增量。 | [reports/experiment_results.md](reports/experiment_results.md) |
| 模型能稳定学到什么？ | **模仿教练**。v29/v29np 2026-10 留出 Ban 52.85% / Pick 47.45%；serve 回放 10 月合计 49.15%、11 月 forward 合计 45.23%。 | [docs/agent_v29_wide_pool.md](docs/agent_v29_wide_pool.md)、[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) |
| 能否做出可信“应然”价值函数？ | **当前不能**。三消融中结构化价值与胜负 r = −0.0044 [−0.0118, +0.0021]；实验 A 三个设定全部 NO-GO。 | [docs/three_ablations_report.md](docs/three_ablations_report.md)、[reports/value_credibility_a.md](reports/value_credibility_a.md) |
| 弱价值上加搜索 / BO7 资源规划有收益吗？ | **没有**。三消融搜索 Top-3 −1.77/−1.47pp；探索性 B/C 中 V_AUDIT 评分 greedy 最高、权重扰动稳定率仅 27.2%，系列赛代理分差 CI 跨 0。 | [reports/search_b_protocol_results.md](reports/search_b_protocol_results.md)、[reports/search_c_protocol_results.md](reports/search_c_protocol_results.md) |
| 线性规划 / 单纯形法求最优 BP 策略可行吗？ | **结构能解，系数不能**。单局面 demo 中纯可加目标 LP 松弛分数变量数 = 0，simplex 直出合法阵容（分路 3/3 对、英雄 0/5 重合）；固定 OOS 440 个 pick 决策上，同池 ILP vs selector Top-3 **−0.73pp [−4.37,+3.23]** 跨 0，全池 ILP −10.10pp [−13.44,−6.77]。 | [docs/ilp_baseline_protocol.md](docs/ilp_baseline_protocol.md)、[reports/ilp_baseline_results.md](reports/ilp_baseline_results.md) |
| RL / OPE / 偏离 meta 能“超过教练”吗？ | **均无正向证据**。序列 PPO 负结果；轨迹级 IPS 的 ESS 从 165 崩到 1–2；偏离 meta 胜率效应 −0.074/SD [−0.114, −0.032]（泄漏修订后）。 | [docs/eval_ope_conclusion.md](docs/eval_ope_conclusion.md)、[reports/dev3_summary.md](reports/dev3_summary.md) |
| 公开 BP 数据里什么有胜负信号？ | **只有队伍实力（Elo）**。时间切分 test AUC：基线 0.596；加英雄质量 0.605、分工/顺序/对手偏好/ban 价值均不涨。91m 日胜率曾显示 0.79，已证实是快照回写当日赛果的泄漏。 | [reports/win_signal_decomposition.md](reports/win_signal_decomposition.md)、[reports/leak_audit.md](reports/leak_audit.md) |
| 把每支队伍 / 教练做成 MoE 专家有用吗？ | **没有**。队伍/教练/风格三种路由全部输给全局模型（−1.6~−5.1pp，16/16 超参组一致）；oracle 上界虽高 +3~5pp，但门控信号不可学（AUC 0.53~0.58）。 | [reports/style_moe_deep_dive.md](reports/style_moe_deep_dive.md)、[reports/team_moe_feasibility.md](reports/team_moe_feasibility.md)、[reports/coach_moe_real.md](reports/coach_moe_real.md) |
| 赛前已知教练身份，静态蒸馏各教练并开 TOP 指标？ | **建模不可行，可作描述指标**。14 教练时间切分：2 个专家>全局、0 个显著为正、4 个显著为负，平均 −2.7pp；LOTO 25 教练 0/25 为正。可蒸馏性跨时间相关仅 0.236，无"稳定好蒸馏教练"可挑。"各教练 TOP"只宜作可解释性/数据质量诊断。 | [reports/coach_distill.md](reports/coach_distill.md) |
| 旧赛事会拖累模仿精度吗？ | **英雄级会，分工级不会**。简化任务：英雄 Top-1 全历史 0.095 → 近期 0.136（+4.1pp），跨 4 切点稳定。完整 selector 复核：全历史 vs 部署短窗口，pick Top-3 **−2.85pp [−4.12,−1.58]**、ban Top-3 **−3.52pp [−4.91,−2.12]**，两阶段均显著更差。分工级无稳定拖累；教练专家切近期更差。 | [reports/league_cutoff.md](reports/league_cutoff.md)、[reports/selector_window_ablation.md](reports/selector_window_ablation.md) |
| 能靠英雄机制互补“发明”下一个 KPL 组合吗？ | **不能**。固定 133 英雄池（~2700 未见组合）+ 时间留出下，规则能力分 / LLM affordance / 人气 / 三者融合的 recall@5 全为 0；早期看好的融合增益在时间留出上完全消失（TEST 比人气基线还差 234 名）。发明信号不在公开 BP 数据里。 | [docs/invention_pilot.md](docs/invention_pilot.md) |

### 0.3 表述边界

- **可以写**：“代理目标收益”“与历史教练动作的一致性”“未观察到可用信号”。
- **不可以写**：“胜率提升”“优于教练”“价值函数已验证”——没有经结果验证的评估器支撑这类结论。
- 实验 A 的 NO-GO 仍是项目结论；随后明确覆盖该停止规则，仅允许探索性 B/C。两者冲突时**以 A 为准**，见 [docs/search_experiments_protocol.md](docs/search_experiments_protocol.md)。

---

<a id="toc-7"></a>

## 1. 研究范式：从“能学吗”到“该信吗”

```mermaid
flowchart LR
  A["历史 BP 数据<br/>9,857 局 / 9,959 有序局"] --> B["规则引擎<br/>全局 BP · 盲选 · 选边"]
  B --> C["序列 BC 基座<br/>v9 / v12"]
  C --> D["候选池 Top-15<br/>v12 ∪ v9"]
  D --> E["冻结 selector<br/>v29 ban + v29np pick"]
  E --> F["已部署 Top-3<br/>imitation track"]
  E -.研究分支.-> G["代理价值 V_SEARCH / V_AUDIT"]
  G -.-> H["对手模型 + beam / PUCT"]
  G -.-> I["系列赛 DP / 资源分配"]
  H -.-> J["无稳健代理收益<br/>NO-GO 仍有效"]
  I -.-> J
  style F fill:#d1fae5,stroke:#059669
  style J fill:#fee2e2,stroke:#dc2626
```

**核心区分 / Key distinction**

| 轨道 / Track | 目标 | 尺子 | 状态 |
|---|---|---|---|
| 模仿 Imitation | P(教练选 h \| 状态) | 专家 Top-1 / Top-3，LOTO 配对 bootstrap | ✅ 可测、已部署 |
| 应然 Normative | argmax P(胜 \| 阵容 + h) | 需要可信价值函数 | ❌ 无可用尺子 |

---

<a id="toc-8"></a>

## 2. 证据账本：按问题组织

### 2.1 已确立的负结果与边界（不要重跑）

| 方向 | 判定 | 出处 |
|---|---|---|
| 单局 / 系列赛胜负模型作主奖励 | 信号不足；AUC ≈ Elo-only；阵容与胜负几乎无关 | [reports/experiment_results.md](reports/experiment_results.md) |
| Q(s,a) 直接学真实胜负 | 单独 Top-1 2.12%，融合后 Top-3 降到 39.21% | [docs/agent_v17_q_head.md](docs/agent_v17_q_head.md) |
| MCTS / rollout rerank / 1-ply minimax | 三消融 Top-3 −1.77/−1.47pp；v18 rerank 9.75/27.75 < 纯 BC 16.50/37.00 | [docs/three_ablations_report.md](docs/three_ablations_report.md)、[docs/agent_v18_rollout.md](docs/agent_v18_rollout.md) |
| 能力 / 关系 / 相位特征进 selector | LOTO 8 赛事 + forward 6 折均不过；相位探针 16.97% ≈ 候选随机 17%；ban 头回退 v29 | [docs/selector_loto_protocol.md](docs/selector_loto_protocol.md)、[docs/agent_v32_phase.md](docs/agent_v32_phase.md) |
| 深度关系机制标签作 selector 特征（dev7） | 有界负：mech−official ban −0.36pp CI[−1.89,+1.21]、pick −0.61pp CI[−1.40,+0.18]；作为教练侧设计意图决策先验仍合法 | [reports/dev7_relation_decision_prior.md](reports/dev7_relation_decision_prior.md)、[docs/hero_relation_decision_priors.md](docs/hero_relation_decision_priors.md) |
| Agent 决策时知识使用 | 已实现「检索 → 边界核验 → 引用/决策」链路（不靠数值特征）；可运行 trace 已产出 | [docs/agent_knowledge_usage.md](docs/agent_knowledge_usage.md)、[reports/agent_knowledge_trace.json](reports/agent_knowledge_trace.json) |
| 直接优化 91m 日胜率 | **优化器诅咒**：教练实际阵容 gain AUC 0.7743，逐步取 max-gain 的阵容 0.4902；48.5% 的 max-gain 候选 win_rate=1.0 来自小样本虚高 | [docs/optimization_vs_imitation.md](docs/optimization_vs_imitation.md) |
| off-policy 反事实 OPE | 单步 IPS 概念错误；轨迹级 ESS 1.30/165（ban）、1.98/165（pick）；DR 无可靠 reward model | [docs/eval_ope_conclusion.md](docs/eval_ope_conclusion.md) |
| 偏离 meta 的“探索收益” | 上下文 surprisal 不显著；全样本外部先验 −0.074/SD [−0.114, −0.032]（泄漏修订后），反 meta 略负 | [reports/dev3_summary.md](reports/dev3_summary.md) |
| “Top-1 已贴信息上限” | **已撤回**：首局首手 LOO 下界 36.65% > selector ban Top-1 29.5%；首 Ban 可达区间 [22.5%, 43.5%] | [reports/dev2_summary.md](reports/dev2_summary.md) |
| 91m 赛事日胜率当 as-of 先验 | **已撤回**：标注日期 d 的快照含当日 KPL 赛果，滞后 1 天 AUC 0.808→0.497；由此撤回 dev1 的 +0.0308/SD 资源价值与 dev3 的 +3.03 英雄质量系数。presence 口径未受污染 | [reports/leak_audit.md](reports/leak_audit.md) |
| 英雄质量 / 分工 / 顺序 / ban 价值的胜率增量 | 安全滞后后统一分解 test AUC 仅基线 0.596 → 0.605（英雄质量），其余不涨；ban 价值系数 −0.182 不显著 | [reports/win_signal_decomposition.md](reports/win_signal_decomposition.md) |
| 队伍 / 教练 / 风格 MoE 专家 | 三种路由全部输给全局（−1.6~−5.1pp）；oracle +3~5pp 显著但门控 AUC 0.53~0.58 不可学；16/16 超参组、LR/GBDT、分工/英雄两层次一致 | [reports/style_moe_deep_dive.md](reports/style_moe_deep_dive.md) |
| 按教练静态蒸馏 + 各教练 TOP 指标 | 无教练显著受益：14 教练时间切分 0 正显著 / 4 负显著（均值 −2.7pp），LOTO 25 教练 0/25 为正；可蒸馏性跨时间相关仅 0.236，"挑好教练部署"不成立 | [reports/coach_distill.md](reports/coach_distill.md) |
| 旧赛事拖累（英雄级）/ 分工级不拖累 | 英雄级：全历史→近期窗口 Top-1 +4.1pp，4/5 滚动切点显著；分工级：方向摇摆，2026-04 显著为负 −1.3pp；教练专家切近期更差 | [reports/league_cutoff.md](reports/league_cutoff.md) |
| BP“分工公式”能当获胜配方 | 分工模板存在（Top-5 覆盖 18% vs 随机 3.2%）但 on-template 无胜率收益（β=+0.003±0.016）；模板漂移是 patch 脉冲式（5/23 对显著）；胜率系数不跨 patch 迁移（相邻相关 −0.05） | [reports/bp_formula_deep.md](reports/bp_formula_deep.md) |
| 序位博弈的胜率收益 | 末 pick 39% 是战边（强规范），但有序特征 AUC 0.490 ≤ 无序 0.497；发动机早出无收益 | [reports/bp_order_game.md](reports/bp_order_game.md) |
| 英雄机制互补 / affordance 预测“研发组合” | 全否证：固定池 recall@5=0；LLM 抽取质量修正（133 英雄、思考模式、稀疏证据）反而不如规则标签；加权融合与时间留出一崩到底。机制分有时间漂移（KB TRAIN 698→TEST 1338）。 | [docs/invention_pilot.md](docs/invention_pilot.md)、`scripts/invention/` |

### 2.2 正在推进的方向

| 方向 | 状态 | 说明 |
|---|---|---|
| 跨局资源价值 | **有界负结果（dev5 已做底）** | 原 +0.0308/SD 是 91m 快照泄漏，已撤回；dev5 用本地归档严格 as-of 强度跑全量 2,396 系列 / 7,289 局，β=+0.0064 [97.5% CI −0.0063,+0.0186]，安慰剂/wild/前后半全不支持，方差缩减规格上界仍 0.0187。**可排除 ≥1.86pp/SD 的效应**，小于该界无分辨力，不再试口径。见 [reports/dev5_resource_value.md](reports/dev5_resource_value.md)、[docs/dev5_resource_value_prereg.md](docs/dev5_resource_value_prereg.md)、[reports/dev1_summary.md](reports/dev1_summary.md)。 |
| 对手意图预测 | **关闭（dev6）** | 弱意图标签可由可见局面预测（test macro-F1 0.256 vs 常数 0.031，Δ +0.224 [0.214,0.235]），但标签与状态特征同源、属标签一致性；队伍历史零增量，且既有两条接法均无动作增益。见 [reports/dev6_opponent_intent.md](reports/dev6_opponent_intent.md)。 |
| 训练赛数据导入（scrim augmentation） | **正向探索性结果，未达稳健、不部署** | 82 局训练赛 pick 手并入 KPL 训练集(唯一差异是训练数据;val/test 仍纯 KPL,无泄漏):pick Top-1 22.97%→23.09%(Δ +0.12pp,CI [−0.57,+0.83],无增益);Top-3 45.27%→**46.12%**(+0.85pp,CI [−0.06,+1.80],方向为正但下界贴 0)。按项目纪律(CI 下界>0 才算稳健)记为正向探索性结果,待更多训练赛数据确认。早前 ban 侧 +5pp 是时间泄漏假象,已作废;真实 player 特征在严格 as-of 下无增益甚至有害。见 [reports/v5_scrim_augmentation_report.md](reports/v5_scrim_augmentation_report.md)、[reports/v5_scrim_ban_player_report.md](reports/v5_scrim_ban_player_report.md)。 |
| 教练盲评 | 工具就绪 | 绕开不可信模拟器的独立尺子，见 [docs/coach_blind_eval.md](docs/coach_blind_eval.md)。 |
| 分钟快照积累 | 进行中 | 实验 A 当前 188 局 / 56 大场；×2 通过率 9%、×4 为 20%，支持 500–1000 局目标。见 [reports/value_credibility_a_diagnostics.md](reports/value_credibility_a_diagnostics.md)。 |
| BP 专用小模型 v41 | **B0 FAIL，路线关闭** | 250-step / 1-seed 初筛：LOTO L>S 仅 1/8（ban 与 pick 均），合并 Δ −1.63pp [Bonferroni CI −3.06,−0.34]；forward 已完成 4 折 0/4，Δ −3.28pp。按预注册关闭「更大模型 / Qwen LoRA / 蒸馏搜索」，不进入 B1。见 [reports/draft_foundation_b0_conclusion.md](reports/draft_foundation_b0_conclusion.md)、[reports/draft_foundation_b0_conclusion.md](reports/draft_foundation_b0_conclusion.md)。 |
| 标签质量 / 意图歧义（L2 软标签） | **L2 FAIL，软标签路线关闭** | 第 0 步固定分布校准尺子：LOTO 8 赛事 NLL ban 2.11 / pick 2.18，ECE 0.031/0.021，熵≈2.2。L2 1-seed 全预算（soft=经验 q vs control=one-hot q，统一 trainer）：soft 在 16/16 fold×phase 全部更差——ΔNLL ban +0.48 [98.75%CI +0.41,+0.56]、pick +0.39 [+0.20,+0.57]，ΔTop-3 −5.0pp / −10.15pp。诊断：经验 q 熵≈2.91、top 概率仅 0.143，软标签把目标摊平、稀释了确定性，未引入可用结构信号。按预注册 §6 关闭软标签/分布匹配路线，不进入 L3（教练盲评软标签）。见 [reports/soft_label_l2_conclusion.md](reports/soft_label_l2_conclusion.md)、[reports/calibration_loto.md](reports/calibration_loto.md)、[docs/agent_l2_soft_labels.md](docs/agent_l2_soft_labels.md)。 |
| 强队 vs 弱队 BP 研究 | **已完成：描述性结论，不建模** | 研究提议：教练多数居中、少数好；强队靠实力上榜；强队间是否借鉴。赛前 Elo 定强弱、无泄漏。Q1 可分性：AUC 0.517 [98.75%CI 0.501,0.532]，置换检验 0.499 证真——边际 PASS，信号真实但极弱。Q3 强队趋同/借鉴：diff≈+0.02（base rate 已排除机械解释），match 聚类 CI 显著、team 聚类不显著 → AMBIGUOUS。Q2 少数好教练：coach_distill 可蒸馏性跨时间相关 0.236、专属模型全劣于全局 → 不成立。总论：排名靠实力（Elo 唯一胜负信号），BP 无稳定强弱语法。见 [reports/team_strength_overall.md](reports/team_strength_overall.md)、[docs/agent_team_strength_bp.md](docs/agent_team_strength_bp.md)。 |
| 跨赛事分布鲁棒 BP 决策学习（Group DRO / CVaR） | **有限正向，不部署** | 严格时间外切分 R 的 5 折双 seed：静态赛事逆频率再平衡 GroupBalance 最差赛事段 Top-3 **+1.52pp [+0.65,+2.39]，5/5 折**；自适应 GroupDRO +0.92pp [−0.03,+1.72] 未过门槛（seed42 单独为正、seed43 复核失败）；样本级 CVaR −6.86pp 稳定更差。完全未见赛事的外推 F（6 折）里 GroupBalance 增益消失（−0.11pp），GroupDRO 仍是 CI 跨 0。指标是教练一致率，不是胜率；不改 selector。见 [reports/group_dro_conclusion.md](reports/group_dro_conclusion.md)、[docs/group_dro_protocol.md](docs/group_dro_protocol.md)。 |
| 跨赛事分布鲁棒 BP 决策学习：selector 同架构复核 | **未复现（七项复核后维持）** | 冻结 LOTO 候选池/base logits，v29np + 部署同款 ban=attn / pick=mlp，只把 listwise 目标从 ERM 换成 GroupBalance；R 5 折双 seed 最差赛事 Top-3 −0.08pp [−0.32,+0.06]（3/5），F 6 折总体 −0.03pp [−0.15,+0.08]（3/6），均 `no_evidence`。第一轮 +1.52pp 未迁移到部署 selector；不改部署。见 [reports/selector_group_balance_conclusion.md](reports/selector_group_balance_conclusion.md)、[docs/selector_group_balance_protocol.md](docs/selector_group_balance_protocol.md)。 |

> **跨赛事分布鲁棒 BP 决策学习**（Cross-Tournament Distributionally Robust BP Decision
> Learning, CT-DRO）于 2026-11-20 收官：赛事级鲁棒训练在浅层全英雄回放策略上有有限正向，
> 但同一机制在部署 selector 上未复现。随后按项目需求把七个证据缺口「挨个重新做」：
> 评价依据（NLL/Brier/ECE + 结果裁判闸门）、干预位置（前移到 base）、组定义（patch/BO 等）、
> 目标超参（η/α/BalancedSampling）、训练预算（1000 step）、统计功效（4 seed）、
> 数据范围（+2 个五 Ban 赛事），每项均先写预注册再运行，阈值不放宽。
> 七项都没有翻盘；更硬的适当评分规则反而显示 5/5 折一致的概率质量退化。
> 所有数字都是教练动作一致率，不是胜率；**是否能提升真实胜负仍未判定**，不改部署，
> 不启动博弈论扩展线。总览见 [reports/seven_gaps_review.md](reports/seven_gaps_review.md)，
> 完整交接见 [docs/FINAL_WRAPUP.md](docs/FINAL_WRAPUP.md)。

> **训练赛数据导入 / Scrimmage augmentation**：把 82 局训练赛的 pick 手并入 KPL 训练后，
> pick Top-3 一致率 **45.27% → 46.12%（+0.85pp）**，Top-1 基本持平（+0.12pp，CI 跨 0）。
> 配对 bootstrap 的 Top-3 CI 为 [−0.06,+1.80]pp，下界压在 0 附近——按项目纪律记为
> **方向为正、未达稳健的探索性结果，不部署**。此前 ban 侧报告的 +5pp 已被证实是
> 时间泄漏假象并作废；真实 player 特征在严格 as-of 下没有可复现增益。
> 指标是与教练动作的一致率，不是胜率。
> Adding 82 scrimmage games' pick hands raised pick Top-3 agreement from 45.27% to
> 46.12% (+0.85pp; paired-bootstrap CI [−0.06,+1.80]pp), while Top-1 was flat.
> Positive direction but not robust — kept exploratory and not deployed.

### 2.3 版本演进速查

| 阶段 | 版本 | 关键结果 | 状态 |
|---|---|---|---|
| 规则工程 + RL | v1–v3 | PPO 学到价值 / 分路但 off-meta；分阶段 BC 使 2026 H2 Top-3 达 23.64% | 历史 |
| 序列 BC | v4–v9 | Transformer + hard-negative ranking；2026-10 Top-3 42.12% | 历史基座 |
| lineup / 外部先验 | v10–v15 | v12 加 lineup + patch（43.18%）；v14 关系 +0.73pp、v15 91m meta +1.27pp | 研究候选 |
| 候选与 selector | v20–v29 | listwise → 分阶段 head → 宽池 + 构成；v29 合计 Top-3 50.15%（+2.30pp） | **部署基座** |
| 特征与偏差修正 | v30–v32 | v30 去退化玩家特征得到 v29np；v31 小样本 +3.6pp 被 LOTO 否定；v32 相位无增益 | v31 已回退 |
| 价值与搜索 | 三消融 / 优化器诅咒 / OPE / A–C / v41 | 价值闸门 NO-GO；搜索无稳健收益；OPE 不可行 | 全部负结果 / 协议 |
| 组合“发明”探索 | affordance / 机制互补 / 信号融合 | LLM 抽 133 英雄 affordance；固定全池 + 时间留出下 recall@5=0，融合增益为过拟合 | 已关闭（负结果） |

---

<a id="toc-9"></a>

## 3. 价值可信度闸门（实验 A → B/C）

```mermaid
flowchart TD
  Q["问题：控制赛前强度后，<br/>阵容能否解释 p8 残差？"] --> P["预注册协议<br/>188 局 / 56 大场"]
  P --> T["三个设定 g：英雄 one-hot / 结构 / meta"]
  T --> G{"全部门槛通过？<br/>ΔR²>0.02 · CI>0 · shuffle 对照"}
  G -- 否 --> N["NO-GO<br/>g_hero −0.0026 · g_struct −0.2174 · g_meta −0.0061"]
  N --> O["显式覆盖：<br/>仅探索性 B / C"]
  O --> B1["B：Top-8 + 4 手 beam / PUCT"]
  O --> C1["C：BO5/BO7 贪心 vs 系列感知"]
  B1 --> R["结果仅称代理目标收益<br/>不改部署"]
  C1 --> R
  G -- 是 --> S["才允许进入正式搜索"]
  style N fill:#fee2e2,stroke:#dc2626
  style O fill:#fef3c7,stroke:#d97706
  style R fill:#dbeafe,stroke:#2563eb
```

**B / C 关键数字**

| 实验 | 规模 | 结果 | 判定 |
|---|---|---|---|
| B 有限深度搜索 | 32 决策点，4 手，每点 1 次 selector 调用 | 合法性 100%；V_AUDIT greedy 0.0563 > beam 0.0519 > PUCT 0.0509；权重扰动稳定率 27.2% | 机制可跑，收益不可信 |
| C 跨局资源搜索 | 30 个 BO5/BO7 × 6 条件 | aware − greedy 代理分 +0.0085，95% CI [−0.0017, +0.0188] 跨 0；w_res=1.0 时反转 | 无稳健代理收益 |

**selector 训练窗口长度扫描（2026-11-19，预注册）**

承接「近期窗口优于全历史」的正面发现，固定 base cache 与 test=2026-10，
只变训练窗口起点（结束统一 2026-08-01），2 seeds 集成：

| 窗口 | pick Top-3 | Δ vs 1 个月 | 95% CI |
|---|---:|---:|---|
| 1 个月 | **44.97%** | — | — |
| 2 个月（主） | 44.79% | −0.18pp | [−0.76, +0.33] |
| 3 个月 | 44.00% | −0.97pp | [−1.70, −0.24] |
| 6 个月 | 43.58% | −1.39pp | [−2.27, −0.48] |
| 全历史 | 43.09% | −1.88pp | [−2.82, −0.88] |

**窗口越长越差、单调下降**；主对比 2 个月 − 1 个月无增益（−0.18pp [−0.76,+0.33]），
3/6 个月与全历史显著更差。全历史臂 0.4309 精确复现既有消融 → 管线可信。
ban 阶段同向：1/2/3/6 月/全历史 = 50.33/50.55/50.73/49.15/49.30%，
2 月 − 1 月 = +0.21pp [−0.45,+0.91] 无增益，6 月与全历史显著更差。
**结论：当前部署的 1 个月窗口已在最优 plateau，本轮无需更换 checkpoint**；
下一步才是指数时间衰减 / patch 对齐 / forward OOS 验证。
协议 [docs/selector_window_sweep_protocol.md](docs/selector_window_sweep_protocol.md)，
结果 [reports/selector_window_sweep_results.md](reports/selector_window_sweep_results.md)。

**ILP 结构性基线（2026-11-19 追加，预注册）**

研究提议「按综合强度定价值系数 $c$，$\max c^\top x$，配合/克制写约束，单纯形法解最优策略」。
拆开看：分路各一、去重、fearless 确实是线性硬约束，且纯可加目标下 base polytope 是整的
（单局面 demo：LP 松弛分数变量数 = 0）；但配合/克制是二次项 $c_{ij}x_ix_j$，线性化后问题已是 MILP，
且项目实测交互项 ≈ 0。固定 OOS 集（8 大场 / 440 pick，as-of meta）结果：

| 臂 | Top-1 | Top-3 | ΔTop-3 vs selector | 95% CI（大场 cluster） |
|---|---:|---:|---:|---|
| selector v29np（S0） | 15.68% | 34.32% | — | — |
| selector + 分路过滤（S1） | 15.68% | 34.09% | −0.23pp | [−0.63, +0.00] |
| ILP 同池（I1，主） | 13.18% | 33.41% | −0.73pp | [−4.37, +3.23] |
| ILP 全池（I2，诊断） | 11.36% | 24.32% | −10.10pp | [−13.44, −6.77] |

判定 **no_evidence**：同池 ILP 改动 47.9% 的决策但一致率没有提升；同池不可行率 39.1%
（top-8 未覆盖所有缺分路，按协议回退 selector）。

同一计的**本地原型** P0/P1/P2（[docs/OPTIMIZER.md](docs/OPTIMIZER.md)、
`src/kplbp/optimizer.py`，自带两阶段单纯形 + 分支定界）也接入了同一固定集：
共用 top-8 候选池、按比赛日 as-of 统计系数，Top-3 分别为 22.95% / 22.27% / 27.27%，
对 selector 的 Δ 为 −11.37 [−15.10,−7.71] / −12.05 [−16.04,−8.54] / −7.05 [−10.21,−4.37]pp，
三臂均显著更低；其 P2 时间外检验也是 −1.1pp、`generalizes=false`。
三条独立证据一致：**瓶颈在可信价值评估，不在求解算法**。
再检验「系数过期/噪声大」：协议 §10 把 P0 系数换成近 60/30/120 天窗口或更强收缩，
主对比 W_60 − W_full = **−0.94pp [−3.96,+1.46]**；尖锐度翻倍或减半都不改变对齐，
说明主因不是系数噪声，而是目标错配（与 [search_credible_judge.md](docs/search_credible_judge.md) 一致）。
协议 [docs/ilp_baseline_protocol.md](docs/ilp_baseline_protocol.md)（§9/§10 为追加），
结果 [reports/ilp_baseline_results.md](reports/ilp_baseline_results.md)、
[reports/optimizer_arms_results.md](reports/optimizer_arms_results.md)、
[reports/coefficient_windows_results.md](reports/coefficient_windows_results.md)，
demo [reports/ilp_demo_single_position.md](reports/ilp_demo_single_position.md)。

---

<a id="toc-10"></a>

## 4. 系统架构与评估尺子

```mermaid
flowchart TB
  subgraph DEP["✅ 已部署 / DEPLOYED"]
    direction LR
    D1["规则掩码<br/>DraftState"] --> D2["序列 BC<br/>v9 / v12"]
    D2 --> D3["候选 Top-15<br/>v12 ∪ v9"]
    D3 --> D4["冻结 selector<br/>v29 / v29np"]
    D4 --> D5["Top-3 推荐<br/>draft_server :8787"]
  end
  subgraph RES["⚠️ 研究分支 / NOT DEPLOYED"]
    direction LR
    R1["代理价值<br/>V_SEARCH / V_AUDIT"] --> R2["对手模型<br/>bc / binding"]
    R2 --> R3["搜索<br/>beam / PUCT"]
    R1 --> R4["系列赛 DP<br/>game_marginal"]
  end
  D4 -.仅研究接口.-> R1
  style DEP fill:#ecfdf5,stroke:#059669
  style RES fill:#fffbeb,stroke:#d97706
```

| 尺子 | 用途 | 结论 / 口径 |
|---|---|---|
| 专家 Top-1 / Top-3 | 衡量“像不像教练” | LOTO 8 赛事，配对差值 + 赛事级 bootstrap；≥6/8 折且 CI 下界 > 0 才保留 |
| 校准 NLL / Brier / ECE | 衡量概率质量 | temperature scaling 几乎无用；置信度真实（高 90% 档 ban 75.2% / pick 77.3%） |
| 价值可信度闸门 | 衡量“有没有可用排序信号” | OOF 增量 R² + 聚类 bootstrap + 标签打乱；当前 NO-GO |
| 教练盲评 | 独立于模拟器的“应然”判断 | 工具就绪，见 [docs/coach_blind_eval.md](docs/coach_blind_eval.md) |

---

<a id="toc-11"></a>

## 5. 数据

### 5.1 来源（只读引用外部 KPL 胜率预测数据集）

> 以下数据来自外部数据集，以只读方式引用；其本地存放路径因环境而异，不写入仓库。
> 复现前设置环境变量 `KPL_SOURCE_ROOT` 指向你的数据根目录（脚本内不再硬编码机器路径）：
> ```bash
> export KPL_SOURCE_ROOT=/path/to/your/kpl-win-rate-project   # Windows: $env:KPL_SOURCE_ROOT='...'
> ```
> 相关的可选变量：`KPL_KB_ROOT`（英雄知识库）、`MUMU_ADB`（模拟器 adb 路径）。
> 见 [docs/data_sources.md](docs/data_sources.md)。

| 文件 | 内容 | 规模 |
|---|---|---|
| `prematch_games_raw.jsonl` | Pick/Ban 集合、赛果、Elo（**无顺序**） | 9,857 局 / 2,571 系列，2020-03 → 2026-10 |
| `data/history/<league>/matches/*.json` | 官方 `bp_list`，**逐手顺序真值** | 2,901 场 / 9,959 局 |
| `prematch_series_raw.csv` | 系列赛胜者（含 BO7 G7） | 2,892 系列，2019 → 2026 |
| `data/raw/*.json` | 官方单局 payload | 127 局，2026 挑战者杯 |
| `data/meta/coach_tenures.csv` | 主教练任期（Liquipedia + 任免公告，confidence=medium） | 176 条 / 41 教练；按队名+日期映射覆盖 78.7% 对局，见 [scripts/coach_map.py](scripts/coach_map.py) |
| 王者营地 H5 / App | 热度、赛事分段、关系、91m 逐日数据 | 可选外部先验，见 [docs/data_sources.md](docs/data_sources.md) |

> **91m 日胜率陷阱**：`赛事` bracket 标注日期 d 的快照含当日 KPL 赛果，作 as-of 特征必须加 ≥2 天滞后；否则会产生 AUC 0.79 的假信号。详见 [reports/leak_audit.md](reports/leak_audit.md)。

```mermaid
flowchart LR
  J["match JSON<br/>bp_list 有序"] --> S["DraftState<br/>逐手 apply"]
  R["prematch_games_raw<br/>集合"] --> RS["合法重构<br/>同队连选块内顺序不可辨识"]
  RS --> S
  S --> M["legal_mask<br/>规则给出合法性"]
  M --> C["BC / selector<br/>只在合法集合内打分"]
  style J fill:#dbeafe,stroke:#2563eb
  style RS fill:#fef3c7,stroke:#d97706
```

**方向铁律**：`*1/*2` 是 team1/team2，`y` 是 team1 是否赢；翻成 camp/蓝方口径时必须同时翻 picks 与 y。见 [docs/data_orientation_audit.md](docs/data_orientation_audit.md)。

### 5.2 从数据验证出的规则

1. **全局 BP 按队伍、跨小局封锁**：同队前 6 局不能重复选同一英雄；对方选过的仍可选；Ban 每局重置。98,530 个 Pick 中同队重复仅 92（0.093%）。
2. **Ban 数**：2020–2024 夏季赛每方 4 Ban；2024 年度总决赛起每方 5 Ban。
3. **顺序模板**：5 Ban 为 `B R B R → B R R B B R → R B R B R B → R B B R`；4 Ban 为 `B R B R → B R R B B R → R B R B → R B B R`；`camp1 = 蓝方 = 首选方`。
4. **BO7 第 7 局**：盲选、无 Ban、无全局 BP、允许镜像；356 个 BO7 中 76 个打到 3-3 但只录到第 6 局，胜者从系列赛表补回。
5. **选边**：上一局败方选下一局边；3-3 时先到 3 胜的队伍选边。

### 5.3 巅峰千强BP数据（私有存储）/ Peak BP data archive (private)

王者营地**巅峰赛 2100–2500 分**的 BP 记录保存在一个**私有存储**（仓库名与地址不公开，
需授权访问）。个人对战记录不进入本仓库（本仓库 `.gitignore` 已忽略 `data/external/camp_player/*`）。

| 项目 | 说明 |
|---|---|
| 数据 | `peak/peak_*.{csv,json}` 巅峰榜快照；`players/<roleId>/bp.csv` 逐局 BP；`raw/<roleId>.zip` 原始 JSON（可选） |
| 爬取 | `python scripts/scrape_camp_peak.py --min-score 2100 --max-score 2500 --out data/external/camp_peak` |
| 爬取 + 上传 | `python scripts/crawl_and_upload_peak_bp.py --max-players 30 --sleep 3` |
| 仅上传 | `python scripts/crawl_and_upload_peak_bp.py --skip-crawl` |
| 含原始 JSON | `python scripts/crawl_and_upload_peak_bp.py --skip-crawl --include-raw` |
| 预演 | `python scripts/crawl_and_upload_peak_bp.py --dry-run --skip-crawl` |

从私有存储聚合的 4,688 局（2026-10→11）已产出**版本强势二人组榜**（描述性 BP 单元，
如"沈梦溪+元流之子(辅助)"71.7%），见 [reports/peak_strong_combos.md](reports/peak_strong_combos.md)。
注意：这是排位强势组合的描述性清单，**不是**协同增益或胜率提升的证据（净偏离被选择偏差污染、master_score 基线失效）。
组合有无独立协同信号的验证结论见 [docs/peak_combo_value.md](docs/peak_combo_value.md)（否证）。

上传脚本通过 `--repo` 指定目标私有仓库地址、`--clone-dir` 指定本地工作目录（路径因环境而异，
不写死），复制后自动 `commit / push`；无变化时不会创建空提交。
**凭证（`.secrets/`、任何含 auth/token/secret 的路径）被明确排除**，且提交前有两道检查。
可用 `--repo` / `--clone-dir` / `--min-score` / `--max-score` 覆盖默认值。
目标仓库地址需使用者自行配置，不包含在本仓库中。

---

<a id="toc-12"></a>

## 6. 环境与模型实现

```mermaid
stateDiagram-v2
  [*] --> Ban1: 首轮 Ban
  Ban1 --> Pick1: 首轮 Pick
  Pick1 --> Ban2: 二轮 Ban
  Ban2 --> Pick2: 二轮 Pick
  Pick2 --> GameEnd: 本局结束
  GameEnd --> Ban1: 下一局（used 池继承）
  GameEnd --> Blind7: BO7 且 3-3
  Blind7 --> SeriesEnd: 巅峰对决
  SeriesEnd --> [*]
```

| 模块 | 文件 | 要点 |
|---|---|---|
| 单局 BP | `src/kplbp/env/draft.py` | 20 手（5 Ban）/ 18 手（4 Ban）；每英雄 15 维动态特征 + 16 维全局特征；规则掩码禁止本局已用、己方系列赛已用（Pick）与对手系列赛已用（Ban，规则 6.2） |
| BO7 系列赛 | `src/kplbp/env/series.py`、`series_value.py` | 两队 used 池与比分；`series_win_prob` / `game_marginal` DP |
| 巅峰对决 | `src/kplbp/env/blind.py` | 蓝先选 5、红后选 5；红方看不到对方选择，允许镜像 |
| 胜负模拟器 | `src/kplbp/env/simulator.py` | 完整集成 AUC 0.608 / Brier 0.240 / ECE 0.015；校准好但区分度弱，**不作部署裁判** |
| 策略 / 选择器 | `src/kplbp/rl/` | 序列 Transformer BC + hard-negative ranking；`SeqBlendRuntime` + `SelectorAssist`；v29 ban attn / v29np pick MLP |
| 探索代理价值 | `src/kplbp/search/proxy_value.py` | V_SEARCH / V_AUDIT 两套固定权重；透明规则分，**不是学出来的价值模型** |

---

<a id="toc-13"></a>

## 7. 实验复现

```bash
# —— 实验 A：价值可信度闸门（NO-GO）——
python -I scripts/build_v12_draft_curves.py
python -I scripts/experiment_value_credibility.py
python -I scripts/experiment_value_credibility_diagnostics.py   # 约 15 分钟

# —— 实验 B / C：探索性搜索（不改部署）——
python -I scripts/experiment_search_b.py --n-games 32
python -I scripts/experiment_search_c.py --n-series 30

# —— 跨赛事 DRO：赛事级 Group DRO / CVaR / ERM（预注册 docs/group_dro_protocol.md）——
.venv_llm\Scripts\python.exe -I scripts/experiment_group_dro.py --protocol R --seeds 42
.venv_llm\Scripts\python.exe -I scripts/experiment_group_dro.py --protocol R --seeds 43 \
  --arms ERM GroupDRO --report reports/group_dro_results_R_seed43.json
.venv_llm\Scripts\python.exe -I scripts/combine_group_dro_seeds.py \
  reports/group_dro_results_R.json reports/group_dro_results_R_seed43.json \
  reports/group_dro_results_R_seed43_balance.json \
  --out reports/group_dro_results_R_multiseed.json --report reports/group_dro_results_R_multiseed.md
.venv_llm\Scripts\python.exe -I scripts/experiment_group_dro.py --protocol F \
  --folds F_2 F_3 F_4 --report reports/group_dro_results_F.json
.venv_llm\Scripts\python.exe -I scripts/experiment_group_dro.py --protocol F \
  --folds F_5 F_6 F_7 --report reports/group_dro_results_F.json --resume
.venv_llm\Scripts\python.exe -I -m pytest tests/test_group_dro.py -q

# —— 跨赛事 DRO 复核：部署 selector 同架构上的 GroupBalance（预注册 docs/selector_group_balance_protocol.md）——
.venv_llm\Scripts\python.exe -I scripts/experiment_selector_group_balance.py \
  --protocol R --seeds 42 43 --steps 250 \
  --report reports/selector_group_balance_results.json
.venv_llm\Scripts\python.exe -I scripts/experiment_selector_group_balance.py \
  --protocol F --folds F_2 F_3 F_4 --seeds 42 43 --steps 250 \
  --report reports/selector_group_balance_results.json --resume
.venv_llm\Scripts\python.exe -I scripts/experiment_selector_group_balance.py \
  --protocol F --folds F_5 F_6 F_7 --seeds 42 43 --steps 250 \
  --report reports/selector_group_balance_results.json --resume
.venv_llm\Scripts\python.exe -I scripts/report_selector_group_balance.py \
  reports/selector_group_balance_results.json --out reports/selector_group_balance_results.md
.venv_llm\Scripts\python.exe -I -m pytest tests/test_selector_group_balance.py -q

# —— 全量三消融 / LOTO ——
python scripts/experiment_three_ablations.py
python scripts/experiment_loto_selector.py --build-cache
python scripts/experiment_loto_selector.py

# —— dev1–dev4：资源价值 / 信息上限 / 偏离 meta / 可检测性（均已加 2 天安全滞后）——
python scripts/dev1_series_resource_value.py --metric win_rate --boot 2000 --placebos 300
python scripts/dev2_entropy_ceiling.py
python scripts/dev3_meta_surprisal.py --prior presence --boot 1000
python scripts/dev4_detectability.py --metric win_rate --reps 300
# dev5：全量、无泄漏、带功效审计的高功效复核（预注册见 docs/dev5_resource_value_prereg.md）
python scripts/dev5_resource_value_power.py --audit --run --boot 2000 --wild 500 --placebos 300 --reps 300

# —— 泄漏审计与胜负信号分解 ——
python scripts/win_signal_decomposition.py
# 91m 快照泄漏的复现证据见 reports/leak_audit.md（滞后 0/1/3/7 天 AUC 对照）

# —— BP 公式 / 序位博弈 ——
python scripts/bp_formula_deep.py
python scripts/bp_order_game.py

# —— 风格模仿 MoE 及四轮深挖 ——
python scripts/build_style_moe_data.py
python scripts/style_moe.py --split time --route team
python scripts/style_moe_gated.py
python scripts/style_moe_diagnose.py
python scripts/style_moe_round_a.py && python scripts/style_moe_round_b.py
python scripts/style_moe_round_c.py && python scripts/style_moe_round_d.py
# 队伍/教练 MoE 可行性：scripts/team_moe_feasibility.py, coach_map.py, coach_moe_real.py
# 教练静态蒸馏 + 各教练 TOP 指标
python scripts/coach_distill.py --level style --split time
python scripts/coach_distill.py --level hero --split time
python scripts/coach_distill.py --level style --split loto
# 赛事切割：旧赛事是否拖累（英雄级正面发现）
python scripts/league_cutoff.py
python scripts/league_cutoff_validate.py
# 完整 selector 框架内复核窗口效应（需先备好 selector_v25_cache_fullhist.pt）
python scripts/selector_window_eval.py --seeds 42 43 --phases pick

# —— 组合“发明”探索（负结果：机制互补无可用信号）——
# 全量 133 英雄 affordance 抽取（LLM_MODEL，开思考、8 分片并行）
python scripts/invention/affordance.py --hero-ids 175 106 519 525 ...   # 或用 _invention_ids.txt
python scripts/invention/merge_shards.py                                 # 合并分片
python scripts/invention/backtest_lift.py                                # lift 标签事件
python scripts/invention/evaluate_fair.py --use llm                      # 固定池公平评估
python scripts/invention/combine_signals.py                              # 信号融合（全样本，会过拟合）
python scripts/invention/combine_holdout.py                              # 时间切分验证（融合增益消失）
# 详见 docs/invention_pilot.md

# —— 图表重建（README 内所有数据图 / 科研指标图）——
python -I scripts/build_readme_data_figures.py

# —— 测试 ——
python -m pytest -q        # 66 passed
```

传统 RL 训练 / 评估流水线（历史研究）见 `scripts/prepare_data.py`、`scripts/train_outcome*.py`、`scripts/train_rl.py`、`scripts/evaluate.py`；Windows / CPU 建议 `torch.set_num_threads(1)` 与线性裁判。

---

<a id="toc-14"></a>

## 8. 仓库结构（常用入口）

```text
KPLBPagentRL/
├─ docs/
│  ├─ figures/                   本 README 的 SVG 图
│  ├─ DEPLOYMENT.md              当前部署与回退核对
│  ├─ selector_loto_protocol.md  稳定的 selector 评估尺子
│  ├─ value_credibility_protocol.md  实验 A 预注册
│  ├─ search_experiments_protocol.md B/C 探索协议
│  ├─ three_ablations_report.md  全量三消融
│  ├─ optimization_vs_imitation.md 优化器诅咒
│  ├─ eval_ope_conclusion.md     OPE 不可行
│  ├─ invention_pilot.md         组合“发明”探索（负结果，含时间留出）
│  └─ player_value.md / agent_v*.md 逐版本研究记录
├─ reports/                      机器报告与逐实验结论（*.md / *.json）
├─ runs/                         checkpoint 与冻结缓存（gitignored）
├─ src/kplbp/
│  ├─ env/  draft / series / blind / simulator / series_value
│  ├─ rl/   policy / seq_policy / seq_runtime / selector_runtime
│  └─ search/proxy_value.py     实验 B/C 的透明代理价值
├─ scripts/
│  ├─ build_readme_data_figures.py  本 README 全部 SVG 图的可复现生成器
│  ├─ invention/                    组合发明探索（affordance 抽取 + backtest + 融合留出）
│  └─ 数据、训练、评估与实验脚本
├─ web/                          单页 BP 交互界面
└─ tests/                        规则 / 模型 / 环境测试
```

---

<a id="toc-15"></a>

## 9. 下一步与研究边界

1. **数据积累**：带分钟快照的比赛扩到 500–1000 局后重跑实验 A 闸门。
2. **容量判定（已结案）**：v41 B0 FAIL，大模型 / LoRA / 蒸馏路线按预注册关闭，见 [reports/draft_foundation_b0_conclusion.md](reports/draft_foundation_b0_conclusion.md)。
3. **L2 软标签（已结案，FAIL）**：软标签在 16/16 折全面更差（ΔNLL +0.39~0.48、ΔTop-3 −5~−10pp），按预注册关闭软标签/分布匹配路线，不进入 L3。见 [reports/soft_label_l2_conclusion.md](reports/soft_label_l2_conclusion.md)。
4. **人类尺子（L3，随 L2 FAIL 不启动）**：教练盲评工具仍就绪，但按 §6 停止规则不再用于软标签方向。
5. **强/弱队 BP 研究（已完成，描述性）**：赛前 Elo 定强弱，Q1 可分性 AUC 0.517 边际 PASS（信号真实但极弱）、Q3 强队趋同 diff≈+0.02 对聚类口径敏感（AMBIGUOUS）、Q2 少数好教练不成立（coach_distill 可蒸馏性相关 0.236）。总论：排名靠实力，BP 无稳定强弱语法，不建模。见 [reports/team_strength_overall.md](reports/team_strength_overall.md)。
6. **信息源而非架构**：MoE 深挖（oracle +3~5pp 显著但门控 AUC 0.53~0.58）、泄漏审计、统一分解三方一致——瓶颈是可观测信息，不是模型容量。下一步只走新信息源（教练盲评、赔率/选手状态），不再试路由/架构变体。
7. **不做**：无可信价值时上 MCTS/PUCT；用 91m 日胜率（未加滞后）直接做 pick 优化；把 OPE 或模拟器胜负当作“超过教练”的证据；把 oracle 上界当成可实现精度；用机制互补 / affordance 从公开 BP 数据里预测“下一个被发明的组合”（时间留出已否证，需训练赛内部数据）。

**边界**：项目价值在于完整工程化 KPL BP 规则与 BO7，用严格切分和预注册规则暴露数据限制，提供可复现的负结果账本——不在于宣称真实胜率提升。

---

<a id="toc-16"></a>

# English Version

<a id="toc-17"></a>

## 0. Current Status (Read This First)

> **Latest research outputs (2026-11-28):** [overview outline + evidence map](docs/papers/beyond_imitation_outline.md),
> [HoKDraftBench v0 protocol](docs/benchmark/HoKDraftBench_v0_protocol.md), and
> [internal T01/T02 baselines](docs/benchmark/HoKDraftBench_v0_baselines.md).
> These are drafts / internal results; no public dataset or leaderboard is claimed.

### 0.1 Deployed weights (the only valid setup after the 2026-11-18 rollback)

| Phase | Checkpoint | Notes |
|---|---|---|
| ban | `runs/selector_v29_ens_ban.pt` | attention + wide pool + role-composition features, **no capability features** (rolled back from v31raw) |
| pick | `runs/selector_v29np_ens_pick.pt` | masked-loss MLP + wide pool + composition, player features removed |

> There is **no** `selector_v29np_ens_ban.pt` in this repository; “v29np” applies to the pick head only.
> See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for the rollback audit.

```bash
python scripts/draft_server.py --port 8787 \
  --selector-ban runs/selector_v29_ens_ban.pt \
  --selector-pick runs/selector_v29np_ens_pick.pt
# http://127.0.0.1:8787
```

### 0.2 Executive summary

| Question | Verdict | Key evidence |
|---|---|---|
| Can historical BP train a credible lineup→win simulator? | **Not with current data.** Well calibrated (ECE 0.015) but weakly discriminative (AUC 0.608 ≈ Elo-only 0.615); series-level 0.675 → 0.675, no gain. | [reports/experiment_results.md](reports/experiment_results.md) |
| What can be learned reliably? | **Imitation of coaches.** v29/v29np 2026-10 holdout: Ban 52.85% / Pick 47.45% Top-3; serving replay 49.15% (Oct), 45.23% (Nov forward). | [docs/agent_v29_wide_pool.md](docs/agent_v29_wide_pool.md), [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) |
| Can a credible normative value function be built? | **Not yet.** In the full ablation, structured value correlates with wins at r = −0.0044 [−0.0118, +0.0021]; all three settings of Experiment A failed the gate. | [docs/three_ablations_report.md](docs/three_ablations_report.md), [reports/value_credibility_a.md](reports/value_credibility_a.md) |
| Does search / BO7 resource planning help on a weak value? | **No.** Search loses 1.77/1.47 pp Top-3 in the ablation; exploratory B/C shows greedy best under V_AUDIT, 27.2% proxy-weight stability, and a CI covering zero for series-level gains. | [reports/search_b_protocol_results.md](reports/search_b_protocol_results.md), [reports/search_c_protocol_results.md](reports/search_c_protocol_results.md) |
| Can RL / OPE / off-meta exploration beat coaches? | **No positive evidence.** Sequential PPO negative; trajectory IPS ESS collapses from 165 to 1–2; off-meta effect −0.074/SD [−0.114, −0.032] after leak fix. | [docs/eval_ope_conclusion.md](docs/eval_ope_conclusion.md), [reports/dev3_summary.md](reports/dev3_summary.md) |
| What in public BP data actually predicts wins? | **Only team strength (Elo).** Temporal-split test AUC: baseline 0.596; adding hero quality 0.605, style/order/opponent-preference/bans add nothing. The apparent 0.79 from 91m daily win rates was a leak (snapshot writes back same-day results). | [reports/win_signal_decomposition.md](reports/win_signal_decomposition.md), [reports/leak_audit.md](reports/leak_audit.md) |
| Does per-team / per-coach MoE help? | **No.** Team/coach/style routing all lose to a global model (−1.6~−5.1 pp, 16/16 hyperparameter settings); oracle upper bound is +3~5 pp but the gate signal is unlearnable (AUC 0.53~0.58). | [reports/style_moe_deep_dive.md](reports/style_moe_deep_dive.md), [reports/team_moe_feasibility.md](reports/team_moe_feasibility.md), [reports/coach_moe_real.md](reports/coach_moe_real.md) |
| Distill each coach with static routing and report per-coach TOP metrics? | **Not for modeling; descriptive only.** 14 coaches, temporal split: 2 experts beat global, 0 significantly positive, 4 significantly negative, mean −2.7 pp; LOTO 25 coaches 0/25 positive. Distillability correlates only 0.236 across time — no stable "good-to-distill" coach. Per-coach TOP is valid as an interpretability/data-quality diagnostic. | [reports/coach_distill.md](reports/coach_distill.md) |
| Do old tournaments drag down imitation accuracy? | **At hero/pick level yes, at division-of-labour level no.** Simplified task: hero Top-1 all-history 0.095 → recent 0.136 (+4.1 pp), stable across 4 rolling origins. Full-selector confirmation (full-history vs deploy window): pick Top-3 **−2.85 pp [−4.12,−1.58]**, ban Top-3 **−3.52 pp [−4.91,−2.12]**, both significantly worse. Style-level no stable drag; coach experts worsen with recent-only data. | [reports/league_cutoff.md](reports/league_cutoff.md), [reports/selector_window_ablation.md](reports/selector_window_ablation.md) |
| Can hero-mechanism complementarity “invent” the next KPL combo? | **No.** With a fixed 133-hero pool (~2700 unseen pairs) and a temporal holdout, rule-based, LLM-affordance, popularity, and fused signals all have recall@5 = 0; the fusion gain seen in-sample vanishes out-of-time (234 ranks worse than the popularity baseline). The invention signal is not in public BP data. | [docs/invention_pilot.md](docs/invention_pilot.md) |

### 0.3 Reporting discipline

- **Allowed wording**: “proxy-objective gain”, “agreement with historical coach actions”, “no usable signal observed”.
- **Forbidden wording**: “win-rate improvement”, “better than coaches”, “validated value function” — no outcome-validated evaluator supports these.
- Experiment A’s NO-GO remains the project verdict. The user explicitly overrode the stop rule for exploratory B/C only; in case of conflict, **A wins**. See [docs/search_experiments_protocol.md](docs/search_experiments_protocol.md).

---

<a id="toc-18"></a>

## 1. Research Paradigm: From Learnability to Credibility

```mermaid
flowchart LR
  A["Historical BP<br/>9,857 games / 9,959 ordered"] --> B["Rule engine<br/>Global BP · blind · side choice"]
  B --> C["Sequence BC<br/>v9 / v12"]
  C --> D["Candidate pool Top-15<br/>v12 union v9"]
  D --> E["Frozen selector<br/>v29 ban + v29np pick"]
  E --> F["Deployed Top-3<br/>imitation track"]
  E -.research only.-> G["Proxy value<br/>V_SEARCH / V_AUDIT"]
  G -.-> H["Opponent models + beam / PUCT"]
  G -.-> I["Series DP / resource planning"]
  H -.-> J["No robust proxy gain<br/>NO-GO still valid"]
  I -.-> J
  style F fill:#d1fae5,stroke:#059669
  style J fill:#fee2e2,stroke:#dc2626
```

| Track | Objective | Measuring instrument | Status |
|---|---|---|---|
| Imitation | P(coach picks h \| state) | Expert Top-1/Top-3, LOTO paired bootstrap | ✅ Measurable, deployed |
| Normative | argmax P(win \| lineup + h) | Requires a credible value function | ❌ No usable instrument |

---

<a id="toc-19"></a>

## 2. Evidence Ledger

### 2.1 Established negative results (do not repeat)

| Line | Verdict | Source |
|---|---|---|
| Win-probability model as primary reward | Signal too weak; AUC ≈ Elo-only; lineup barely related to outcome | [reports/experiment_results.md](reports/experiment_results.md) |
| Q(s,a) trained on real wins | Standalone Top-1 2.12%; fusion drops Top-3 to 39.21% | [docs/agent_v17_q_head.md](docs/agent_v17_q_head.md) |
| MCTS / rollout rerank / 1-ply minimax | Ablation Top-3 −1.77/−1.47 pp; v18 rerank 9.75/27.75 below BC 16.50/37.00 | [docs/three_ablations_report.md](docs/three_ablations_report.md), [docs/agent_v18_rollout.md](docs/agent_v18_rollout.md) |
| Capability / relation / phase features in selector | All fail LOTO 8 tournaments + forward 6 folds; phase-only probe 16.97% ≈ random 17%; ban head rolled back | [docs/selector_loto_protocol.md](docs/selector_loto_protocol.md), [docs/agent_v32_phase.md](docs/agent_v32_phase.md) |
| Optimizing daily 91m win rates | **Optimizer’s curse**: coach lineups gain AUC 0.7743, greedy max-gain lineups 0.4902; 48.5% of max-gain candidates have win_rate = 1.0 from tiny samples | [docs/optimization_vs_imitation.md](docs/optimization_vs_imitation.md) |
| Off-policy evaluation | Single-step IPS is conceptually wrong; trajectory ESS 1.30/165 (ban), 1.98/165 (pick); DR lacks a reliable reward model | [docs/eval_ope_conclusion.md](docs/eval_ope_conclusion.md) |
| Off-meta “exploration return” | Contextual surprisal not significant; full-sample prior −0.074/SD [−0.114, −0.032] after leak fix, i.e. slightly negative | [reports/dev3_summary.md](reports/dev3_summary.md) |
| “Top-1 is at the information ceiling” | **Retracted**: first-pick LOO lower bound 36.65% > selector ban Top-1 29.5%; first-ban reachable interval [22.5%, 43.5%] | [reports/dev2_summary.md](reports/dev2_summary.md) |
| 91m daily win rate as as-of prior | **Retracted**: the 赛事 snapshot labelled date d contains same-day KPL results; +1 day lag drops AUC 0.808→0.497. This retracts dev1’s +0.0308/SD resource value and dev3’s +3.03 hero-quality coefficient. presence metric is unaffected | [reports/leak_audit.md](reports/leak_audit.md) |
| Win signal of hero quality / style / order / bans | Safe-lag decomposition: test AUC only 0.596 baseline → 0.605 (hero quality); others add nothing; ban-value coefficient −0.182 not significant | [reports/win_signal_decomposition.md](reports/win_signal_decomposition.md) |
| Team / coach / style MoE experts | All three routings lose to global (−1.6~−5.1 pp); oracle +3~5 pp significant but gate AUC 0.53~0.58 unlearnable; consistent across 16/16 settings, LR/GBDT, style/hero levels | [reports/style_moe_deep_dive.md](reports/style_moe_deep_dive.md) |
| Static per-coach distillation + per-coach TOP | No coach benefits significantly: 14 coaches temporal 0 sig-positive / 4 sig-negative (mean −2.7 pp), LOTO 25 coaches 0/25 positive; distillability correlates only 0.236 across time, so "pick good coaches" fails | [reports/coach_distill.md](reports/coach_distill.md) |
| Old tournaments drag (hero level) / no drag (style level) | Hero: all-history→recent Top-1 +4.1 pp, significant in 4/5 rolling origins. Full selector confirmation: 30k full-history rows vs 1.1k deploy-window rows, pick Top-3 **−2.85 pp [−4.12,−1.58] significantly worse**. Style: direction wobbles; coach experts worsen with recent-only data | [reports/league_cutoff.md](reports/league_cutoff.md), [reports/selector_window_ablation.md](reports/selector_window_ablation.md) |
| BP “division-of-labour formula” as a winning recipe | A template exists (Top-5 coverage 18% vs random 3.2%) but on-template has no win return (β=+0.003±0.016); drift is patch-pulse (5/23 adjacent pairs significant); win coefficients do not transfer across patches (adjacent corr −0.05) | [reports/bp_formula_deep.md](reports/bp_formula_deep.md) |
| Order-game win return | 39% of last picks are 战边 (strong norm), but ordered features AUC 0.490 ≤ unordered 0.497; engine-early has no gain | [reports/bp_order_game.md](reports/bp_order_game.md) |
| Hero-mechanism complementarity / affordance predicts “R&D combos” | Fully refuted: recall@5 = 0 on the fixed pool; fixing LLM extraction quality (133 heroes, thinking mode, sparse evidence) does not beat rule labels; fusion and temporal holdout collapse. Mechanism scores drift over time (KB TRAIN 698 → TEST 1338). | [docs/invention_pilot.md](docs/invention_pilot.md), `scripts/invention/` |
| Soft-label / distribution-matching selector (L2) | Worse on 16/16 fold×phase: ΔNLL +0.48/+0.39 [98.75% CI all positive], ΔTop-3 −5.0/−10.15 pp, NLL sign 0/8. Empirical q entropy ≈2.91 (top-prob 0.143); flattening the target dilutes certainty without adding structure. Pre-registered FAIL closes the line, no L3. | [reports/soft_label_l2_conclusion.md](reports/soft_label_l2_conclusion.md), [docs/agent_l2_soft_labels.md](docs/agent_l2_soft_labels.md) |
| Strong vs weak team BP grammar | As-of Elo defines strength (leak-free). Q1 separability AUC 0.517 [98.75% CI 0.501,0.532], label-shuffle 0.499 → real but tiny signal. Q3 strong-team reuse diff ≈ +0.02 (base rate ruled out), match-cluster CI significant but team-cluster not → AMBIGUOUS. Q2 "few good coaches" unsupported (coach_distill distillability corr 0.236). Rankings follow strength; BP has no stable strong/weak grammar. | [reports/team_strength_overall.md](reports/team_strength_overall.md), [docs/agent_team_strength_bp.md](docs/agent_team_strength_bp.md) |

### 2.2 Active threads

| Direction | Status | Notes |
|---|---|---|
| Cross-game resource value | **Bounded negative (dev5, closed)** | The +0.0308/SD estimate was 91m snapshot write-back and was retracted. dev5 uses leakage-free archive-derived as-of strength over all 2,396 series / 7,289 games: β=+0.0064 [97.5% CI −0.0063,+0.0186]; placebos, wild bootstrap and split-half all fail to support it, and the variance-reduction spec does not tighten the bound. **Effects ≥1.86pp/SD are excluded**; smaller effects remain unresolved. See [reports/dev5_resource_value.md](reports/dev5_resource_value.md), [docs/dev5_resource_value_prereg.md](docs/dev5_resource_value_prereg.md). |
| Opponent intent prediction | **Closed (dev6)** | Weak intent labels are predictable from visible state (test macro-F1 0.256 vs prior 0.031, Δ +0.224 [0.214,0.235]), but the labeler shares the state features (label consistency, not mind-reading); team history adds nothing and prior attempts showed no action gain. See [reports/dev6_opponent_intent.md](reports/dev6_opponent_intent.md). |
| Scrimmage-data augmentation | **Positive but not robust; exploratory, not deployed** | 82 scrimmage games' pick hands added to KPL training (training data is the only difference; val/test remain pure KPL, no leakage): pick Top-1 22.97%→23.09% (Δ +0.12pp, CI [−0.57,+0.83], no gain); Top-3 45.27%→**46.12%** (+0.85pp, CI [−0.06,+1.80], positive direction, lower bound at zero). By the project gate (CI lower bound > 0 required), this is a positive exploratory result pending more scrimmage data. The earlier +5pp ban result was a temporal-leak artifact and is retracted; real player features show no gain or are harmful under strict as-of. See [reports/v5_scrim_augmentation_report.md](reports/v5_scrim_augmentation_report.md), [reports/v5_scrim_ban_player_report.md](reports/v5_scrim_ban_player_report.md). |
| Coach blind evaluation | Tooling ready | An independent yardstick bypassing the unreliable simulator: [docs/coach_blind_eval.md](docs/coach_blind_eval.md). |
| Minute-snapshot accumulation | Ongoing | Experiment A has 188 games / 56 series; ×2 sample passes the gate 9% of the time, ×4 20%, supporting a 500–1000 game target. See [reports/value_credibility_a_diagnostics.md](reports/value_credibility_a_diagnostics.md). |
| BP foundation model (v41) | **B0 FAIL, line closed** | 250-step / 1-seed screening: L beats S in only 1/8 LOTO folds (both phases), combined Δ −1.63pp [Bonferroni CI −3.06,−0.34]; completed forward folds 0/4, Δ −3.28pp. Pre-registered rule closes larger models / Qwen LoRA / distillation search; no B1. See [reports/draft_foundation_b0_conclusion.md](reports/draft_foundation_b0_conclusion.md). |

### 2.3 Version map

| Stage | Versions | Key result | Status |
|---|---|---|---|
| Rules + RL | v1–v3 | PPO learns value/coverage but off-meta; staged BC fusion reaches 23.64% Top-3 on 2026 H2 | Historical |
| Sequence BC | v4–v9 | Transformer + hard-negative ranking; 42.12% Top-3 on 2026-10 | Historical backbone |
| Lineup / external priors | v10–v15 | v12 adds lineup/patch (43.18%); v14 relations +0.73 pp, v15 91m meta +1.27 pp | Research candidates |
| Candidates & selector | v20–v29 | Listwise → phase heads → wide pool + composition; v29 50.15% Top-3 (+2.30 pp) | **Deployed backbone** |
| Feature & bias audit | v30–v32 | v30 removes degenerate player features → v29np; v31 +3.6 pp from n=332 refuted; v32 phase no gain | v31 rolled back |
| Value & search | Ablations / optimizer curse / OPE / A–C / v41 | NO-GO gate, no robust search gain, OPE infeasible | Negative results / protocols |
| Combo “invention” probe | affordance / mechanism complementarity / fusion | LLM extracts 133 heroes; recall@5 = 0 on fixed pool + temporal holdout; fusion gain is overfit | Closed (negative) |

---

<a id="toc-20"></a>

## 3. Value-Credibility Gate (Experiment A → B/C)

```mermaid
flowchart TD
  Q["Question: after controlling pre-match strength,<br/>does lineup explain p8 residuals?"] --> P["Pre-registered protocol<br/>188 games / 56 series"]
  P --> T["Three g settings: hero one-hot / structure / meta"]
  T --> G{"All thresholds passed?<br/>delta R2 > 0.02 · CI > 0 · shuffle control"}
  G -- No --> N["NO-GO<br/>g_hero -0.0026 · g_struct -0.2174 · g_meta -0.0061"]
  N --> O["Explicit user override:<br/>exploratory B / C only"]
  O --> B1["B: Top-8 + 4-ply beam / PUCT"]
  O --> C1["C: BO5/BO7 greedy vs series-aware"]
  B1 --> R["Proxy-objective gains only<br/>no deployment change"]
  C1 --> R
  G -- Yes --> S["Formal search would be allowed"]
  style N fill:#fee2e2,stroke:#dc2626
  style O fill:#fef3c7,stroke:#d97706
  style R fill:#dbeafe,stroke:#2563eb
```

| Experiment | Scale | Result | Verdict |
|---|---|---|---|
| B · bounded-depth search | 32 decisions, 4 plies, one selector call each | Legality 100%; V_AUDIT greedy 0.0563 > beam 0.0519 > PUCT 0.0509; 27.2% proxy-weight stability | Mechanism works, gains not credible |
| C · cross-game resource search | 30 BO5/BO7 series × 6 conditions | aware − greedy proxy margin +0.0085, 95% CI [−0.0017, +0.0188] crosses zero; sign flips at high resource weight | No robust proxy gain |

---

<a id="toc-21"></a>

## 4. System Architecture and Evaluation

```mermaid
flowchart TB
  subgraph DEP["DEPLOYED"]
    direction LR
    D1["Rule mask<br/>DraftState"] --> D2["Sequence BC<br/>v9 / v12"]
    D2 --> D3["Candidates Top-15<br/>v12 union v9"]
    D3 --> D4["Frozen selector<br/>v29 / v29np"]
    D4 --> D5["Top-3 serving<br/>draft_server :8787"]
  end
  subgraph RES["RESEARCH · NOT DEPLOYED"]
    direction LR
    R1["Proxy value<br/>V_SEARCH / V_AUDIT"] --> R2["Opponent models<br/>bc / binding"]
    R2 --> R3["Search<br/>beam / PUCT"]
    R1 --> R4["Series DP<br/>game_marginal"]
  end
  D4 -.research interface.-> R1
  style DEP fill:#ecfdf5,stroke:#059669
  style RES fill:#fffbeb,stroke:#d97706
```

| Instrument | What it measures | Conclusion / protocol |
|---|---|---|
| Expert Top-1 / Top-3 | Imitation of coaches | LOTO, 8 tournaments, paired deltas + tournament-level bootstrap; keep only if ≥6/8 folds and CI lower bound > 0 |
| NLL / Brier / ECE | Probability quality | Temperature scaling nearly useless; confidence is real (top-90% bucket: ban 75.2%, pick 77.3%) |
| Value-credibility gate | Usable ranking signal? | OOF incremental R² + clustered bootstrap + label shuffle; currently NO-GO |
| Coach blind evaluation | Outcome-independent normative judgement | Tooling ready: [docs/coach_blind_eval.md](docs/coach_blind_eval.md) |

---

<a id="toc-22"></a>

## 5. Data

### 5.1 Sources (read-only reference to an external KPL win-rate prediction dataset)

> The data below comes from an external dataset referenced read-only. Its local
> storage path is environment-specific and is not written into the repository.
> Before reproducing, set the `KPL_SOURCE_ROOT` environment variable to your data
> root (scripts no longer hard-code machine paths):
> ```bash
> export KPL_SOURCE_ROOT=/path/to/your/kpl-win-rate-project   # Windows: $env:KPL_SOURCE_ROOT='...'
> ```
> Optional: `KPL_KB_ROOT` (hero knowledge base), `MUMU_ADB` (emulator adb path).
> See [docs/data_sources.md](docs/data_sources.md).

| File | Content | Scale |
|---|---|---|
| `prematch_games_raw.jsonl` | Pick/Ban sets, outcomes, Elo (**unordered**) | 9,857 games / 2,571 series, 2020-03 → 2026-10 |
| `data/history/<league>/matches/*.json` | Official `bp_list`, **ordered ground truth** | 2,901 matches / 9,959 games |
| `prematch_series_raw.csv` | Series winners (including BO7 game 7) | 2,892 series, 2019 → 2026 |
| `data/raw/*.json` | Official single-game payloads | 127 games, 2026 Challenger Cup |
| `data/meta/coach_tenures.csv` | Head-coach tenures (Liquipedia + announcements, confidence=medium) | 176 rows / 41 coaches; team+date mapping covers 78.7% of games, see [scripts/coach_map.py](scripts/coach_map.py) |
| King of Glory Camp H5 / App | Popularity, event bracket, relations, 91m daily data | Optional external priors: [docs/data_sources.md](docs/data_sources.md) |

> **91m win-rate trap**: the 赛事 snapshot labelled date d contains same-day KPL results. As-of features need a ≥2-day lag; otherwise a spurious AUC 0.79 appears. See [reports/leak_audit.md](reports/leak_audit.md).

```mermaid
flowchart LR
  J["match JSON<br/>ordered bp_list"] --> S["DraftState<br/>step-by-step apply"]
  R["prematch_games_raw<br/>sets only"] --> RS["Legal reconstruction<br/>within-block order unidentifiable"]
  RS --> S
  S --> M["legal_mask<br/>rules define legality"]
  M --> C["BC / selector<br/>scores legal heroes only"]
  style J fill:#dbeafe,stroke:#2563eb
  style RS fill:#fef3c7,stroke:#d97706
```

**Orientation rule**: `*1/*2` mean team1/team2, and `y` means “team1 won”. When converting to camp/blue perspective, flips must apply to picks **and** y simultaneously. See [docs/data_orientation_audit.md](docs/data_orientation_audit.md).

### 5.2 Rules verified from data

1. **Global BP is per-team and cross-game**: a team cannot repeat a hero in the first six games of a series; opponent-used heroes remain available; bans reset each game. Only 92 of 98,530 picks (0.093%) repeat within a team.
2. **Ban counts**: four per side in 2020–2024 Summer; five per side from the 2024 Annual Finals.
3. **Order templates**: 5-ban `B R B R → B R R B B R → R B R B R B → R B B R`; 4-ban `B R B R → B R R B B R → R B R B → R B B R`; `camp1 = blue = first picker`.
4. **BO7 game 7**: blind draft, no bans, no global BP, mirrors allowed. 76 of 356 BO7s reached 3–3 but only six games were recorded; winners come from the series table.
5. **Side choice**: the previous game’s loser chooses the next side; at 3–3 the team that first reached three wins chooses.

### 5.3 Peak BP data archive (private) / 巅峰千强BP数据

BP records from Camp peak-tier **2100–2500** games live in a **private storage**
(repository name and address withheld; access requires authorization). Personal
battle records never enter this repo.

| Item | Detail |
|---|---|
| Data | `peak/peak_*.{csv,json}` leaderboard snapshots; `players/<roleId>/bp.csv`; `raw/<roleId>.zip` (optional) |
| Crawl | `python scripts/scrape_camp_peak.py --min-score 2100 --max-score 2500 --out data/external/camp_peak` |
| Crawl + publish | `python scripts/crawl_and_upload_peak_bp.py --max-players 30 --sleep 3` |
| Publish only | `python scripts/crawl_and_upload_peak_bp.py --skip-crawl` |
| Include raw | `python scripts/crawl_and_upload_peak_bp.py --skip-crawl --include-raw` |
| Dry run | `python scripts/crawl_and_upload_peak_bp.py --dry-run --skip-crawl` |

The 4,688 aggregated games from private storage (2026-10→11) produced a
**version-strong two-hero combo list** (descriptive BP units, e.g.
"Shen Mengxi + Yuanliu Support" 71.7%) — see [reports/peak_strong_combos.md](reports/peak_strong_combos.md).
This is a descriptive list of *ranked* strong combos, **not** evidence of synergy or win-rate gain
(the lift is contaminated by selection bias; the master_score baseline is inert).
The test for whether combos carry independent synergy is negative — see [docs/peak_combo_value.md](docs/peak_combo_value.md).

The publish script takes the target private repo address via `--repo` and a local
working directory via `--clone-dir` (path is environment-specific, not hard-coded),
then commits/pushes automatically; no commit is made when nothing changed.
**Credentials are explicitly excluded** (`.secrets/`, any path containing
auth/token/secret), with two pre-commit guards. The target repo address must be
configured by the user and is not included in this repository.

---

<a id="toc-23"></a>

## 6. Environment and Models

```mermaid
stateDiagram-v2
  [*] --> Ban1: ban phase 1
  Ban1 --> Pick1: pick phase 1
  Pick1 --> Ban2: ban phase 2
  Ban2 --> Pick2: pick phase 2
  Pick2 --> GameEnd: game over
  GameEnd --> Ban1: next game (used pool inherited)
  GameEnd --> Blind7: BO7 at 3-3
  Blind7 --> SeriesEnd: blind decider
  SeriesEnd --> [*]
```

| Module | File | Highlights |
|---|---|---|
| Single draft | `src/kplbp/env/draft.py` | 20 steps (5 bans) / 18 (4 bans); 15-D per-hero + 16-D global features; masks block current-game used, own series-used (pick) and opponent series-used (ban, rule 6.2) |
| BO7 series | `src/kplbp/env/series.py`, `series_value.py` | Per-team used pools and score; `series_win_prob` / `game_marginal` DP |
| Blind decider | `src/kplbp/env/blind.py` | Blue picks five first, red follows without seeing them; mirrors allowed |
| Outcome simulator | `src/kplbp/env/simulator.py` | Full ensemble AUC 0.608 / Brier 0.240 / ECE 0.015; well calibrated but weak — **not a deployment judge** |
| Policy / selector | `src/kplbp/rl/` | Sequence Transformer BC + hard-negative ranking; `SeqBlendRuntime` + `SelectorAssist`; v29 attention ban / v29np MLP pick |
| Exploratory proxy value | `src/kplbp/search/proxy_value.py` | V_SEARCH / V_AUDIT fixed weight sets; transparent rules, **not a learned value model** |

---

<a id="toc-24"></a>

## 7. Reproduction

```bash
# Experiment A: value-credibility gate (NO-GO)
python -I scripts/build_v12_draft_curves.py
python -I scripts/experiment_value_credibility.py
python -I scripts/experiment_value_credibility_diagnostics.py   # ~15 min

# Experiments B / C: exploratory search (no deployment change)
python -I scripts/experiment_search_b.py --n-games 32
python -I scripts/experiment_search_c.py --n-series 30

# Full three-way ablation / LOTO
python scripts/experiment_three_ablations.py
python scripts/experiment_loto_selector.py --build-cache
python scripts/experiment_loto_selector.py

# dev1–dev4: resource value / information ceiling / off-meta / detectability (all with 2-day safe lag)
python scripts/dev1_series_resource_value.py --metric win_rate --boot 2000 --placebos 300
python scripts/dev2_entropy_ceiling.py
python scripts/dev3_meta_surprisal.py --prior presence --boot 1000
python scripts/dev4_detectability.py --metric win_rate --reps 300
# dev5: full-sample, leakage-free high-power replication (prereg in docs/dev5_resource_value_prereg.md)
python scripts/dev5_resource_value_power.py --audit --run --boot 2000 --wild 500 --placebos 300 --reps 300

# Leak audit and win-signal decomposition
python scripts/win_signal_decomposition.py
# Evidence for the 91m snapshot leak (lag 0/1/3/7 AUC comparison) is in reports/leak_audit.md

# BP formula / order game
python scripts/bp_formula_deep.py
python scripts/bp_order_game.py

# Style-imitation MoE and its four-round deep dive
python scripts/build_style_moe_data.py
python scripts/style_moe.py --split time --route team
python scripts/style_moe_gated.py
python scripts/style_moe_diagnose.py
python scripts/style_moe_round_a.py && python scripts/style_moe_round_b.py
python scripts/style_moe_round_c.py && python scripts/style_moe_round_d.py
# Team/coach MoE feasibility: scripts/team_moe_feasibility.py, coach_map.py, coach_moe_real.py
# Static per-coach distillation + per-coach TOP metrics
python scripts/coach_distill.py --level style --split time
python scripts/coach_distill.py --level hero --split time
python scripts/coach_distill.py --level style --split loto
# League cutoff: do old tournaments drag performance? (positive finding at hero level)
python scripts/league_cutoff.py
python scripts/league_cutoff_validate.py
# Full-selector confirmation of the window effect (needs selector_v25_cache_fullhist.pt)
python scripts/selector_window_eval.py --seeds 42 43 --phases pick

# Combo "invention" probe (negative result: no usable mechanism signal)
# Full 133-hero affordance extraction (LLM_MODEL, thinking on, 8 parallel shards)
python scripts/invention/affordance.py --hero-ids 175 106 519 525 ...   # or use _invention_ids.txt
python scripts/invention/merge_shards.py                                 # merge shards
python scripts/invention/backtest_lift.py                                # lift-labelled events
python scripts/invention/evaluate_fair.py --use llm                      # fixed-pool fair evaluation
python scripts/invention/combine_signals.py                              # signal fusion (in-sample, overfits)
python scripts/invention/combine_holdout.py                              # temporal split (fusion gain vanishes)
# See docs/invention_pilot.md

# Rebuild every data / research figure embedded in this README
python -I scripts/build_readme_data_figures.py

# Tests
python -m pytest -q        # 66 passed
```

Legacy RL training/evaluation pipelines live in `scripts/prepare_data.py`, `train_outcome*.py`, `train_rl.py`, `evaluate.py`. On Windows/CPU use `torch.set_num_threads(1)` and the linear simulator.

---

<a id="toc-25"></a>

## 8. Repository Layout (Common Entry Points)

```text
KPLBPagentRL/
├─ docs/
│  ├─ figures/                   SVG figures used in this README
│  ├─ DEPLOYMENT.md              deployed weights and rollback audit
│  ├─ selector_loto_protocol.md  stable selector evaluation protocol
│  ├─ value_credibility_protocol.md  Experiment A pre-registration
│  ├─ search_experiments_protocol.md B/C exploratory protocol
│  ├─ three_ablations_report.md  full-scale ablation
│  ├─ optimization_vs_imitation.md optimizer's curse
│  ├─ eval_ope_conclusion.md     OPE infeasibility
│  ├─ invention_pilot.md         combo "invention" probe (negative, with temporal holdout)
│  └─ player_value.md / agent_v*.md per-version records
├─ reports/                      machine reports and study conclusions
├─ runs/                         checkpoints and frozen caches (gitignored)
├─ src/kplbp/
│  ├─ env/  draft / series / blind / simulator / series_value
│  ├─ rl/   policy / seq_policy / seq_runtime / selector_runtime
│  └─ search/proxy_value.py     transparent proxy value for B/C
├─ scripts/
│  ├─ build_readme_data_figures.py reproducible generator for all README figures
│  ├─ invention/                    combo invention probe (affordance + backtest + fusion holdout)
│  └─ data, training, evaluation and experiments
├─ web/                          single-page BP interface
└─ tests/                        rule / model / environment tests
```

---

<a id="toc-26"></a>

## 9. Next Steps and Boundaries

1. **Accumulate data**: expand minute-snapshot games to 500–1000, then rerun the Experiment A gate.
2. **Capacity test (closed)**: v41 B0 FAIL; the larger-model / LoRA / distillation line is closed by pre-registered rule, see [reports/draft_foundation_b0_conclusion.md](reports/draft_foundation_b0_conclusion.md).
3. **L2 soft labels (closed, FAIL)**: soft labels were worse on 16/16 fold×phase (ΔNLL +0.39~0.48, ΔTop-3 −5~−10pp); the soft-label / distribution-matching line is closed by pre-registered rule, no L3. See [reports/soft_label_l2_conclusion.md](reports/soft_label_l2_conclusion.md).
4. **Human yardstick (L3, not started following L2 FAIL)**: the coach blind-eval tool remains ready but is not used for the soft-label direction per the §6 stop rule.
5. **Strong vs weak team BP study (done, descriptive)**: as-of Elo defines strength. Q1 separability AUC 0.517, marginal PASS (real but tiny signal); Q3 strong-team convergence diff ≈ +0.02, cluster-unit sensitive (AMBIGUOUS); Q2 "few good coaches" not supported (coach_distill distillability corr 0.236). Overall: rankings follow strength, BP has no stable strong/weak grammar; no modelling. See [reports/team_strength_overall.md](reports/team_strength_overall.md).
6. **Information sources, not architecture**: the MoE deep dive (oracle +3~5 pp significant but gate AUC 0.53~0.58), leak audit, and signal decomposition all agree — the bottleneck is observable information, not model capacity. Only pursue new sources (coach blind eval, odds/player state); stop trying routing/architecture variants.
7. **Do not**: add MCTS/PUCT without credible value; optimize picks directly on (unlagged) daily 91m win rates; treat OPE or simulator wins as evidence of beating coaches; treat the oracle upper bound as achievable accuracy; use mechanism complementarity / affordance to predict the “next invented combo” from public BP data (refuted by a temporal holdout — this needs internal scrimmage data).

**Boundary**: the project’s value lies in engineering the full KPL BP/BO7 ruleset, exposing data limits through strict splits and pre-registered rules, and maintaining a reproducible ledger of negative results — not in claiming real win-rate gains.

---

<a id="toc-27"></a>

## 第三方与授权 / Third-Party and Licensing

- 数据来自公开赛事页面与现有 KPL Insight 项目本地归档；本项目只读引用，不重新分发原始数据。
  Data comes from public match pages and a local KPL Insight archive; this project only reads it and does not redistribute raw data.
- 英雄 / 战队 / 选手名称与图标版权归腾讯及相关方所有。
  Hero, team and player names and icons belong to Tencent and the relevant rights holders.
- 本项目仅用于学习与研究，不构成官方预测或博彩建议。
  This project is for learning and research only; it is not official prediction or betting advice.

---
---

<a id="toc_part2"></a>

# 第二部分：大盘 BP 研究 / Part II: Dapan BP Research

> 面向**巅峰赛 / 排位**的普通玩家 BP 研究。这里研究的是"大盘数据的 BP 是什么样子"，
> 产物是规律、数据与结论；面向普通玩家的产品由另一个项目取用这些结论包装，**不在本仓库**。
> 完整研究计划见 [docs/dapan_bp_research_plan.md](docs/dapan_bp_research_plan.md)。

<a id="toc-29"></a>

## II.0 定位与硬约束

第一部分（KPL）的结论**不能直接搬到第二部分**：巅峰赛 1350+ 与 KPL 的英雄 Pick 率 Spearman 相关仅 **−0.007**，两个 meta 几乎不相关。因此大盘 BP 必须在自己的数据上重估，KPL 只作为战术知识的来源之一（组合 / 克制）。

| 硬约束 | 依据 | 对研究的影响 |
|---|---|---|
| 排位 meta ≠ 职业 meta（Pick ρ=−0.007） | [docs/data_sources.md](docs/data_sources.md) §3.2 | 大盘价值模型独立建模，不搬 KPL 参数 |
| 组合无独立胜负信号（AUC 0.5362 vs 0.5361） | [docs/peak_combo_value.md](docs/peak_combo_value.md) | 组合只做频率 / 知识库 / 迁移性，不做胜率预报 |
| 对位残差在赛事价值模型冗余 | [docs/bp_decision_aid.md](docs/bp_decision_aid.md) | 对位只做解释性提示，不做主排序信号 |

<a id="toc-30"></a>

## II.1 三种 BP 顺序

pick 阶段相同（1-2-2-1 / 1-2-1，红 5 康特位），区别只在 ban：

| 模式 | 第一轮 ban | 第二轮 ban | 归属 |
|---|---|---|---|
| KPL 赛事 | 每队 2（`2+3`） | 每队 3 | 第一部分 |
| **巅峰千强** | 每队 3（`3+2`，6 个一次性透明） | 每队 2 | 第二部分 |
| **巅峰千强以下 / 排位** | 双方同时各 ban 5（一次性） | 无 | 第二部分 |

> 注意：这与 KPL 的"先 ban 2、后 ban 3"相反——巅峰千强是**先 3 后 2**，且首轮 6 ban 全透明。三套顺序在第二部分 D6 建模。

<a id="toc-31"></a>

## II.2 数据资产

| 数据 | 规模 | 口径 |
|---|---|---|
| 巅峰千强对局 BP | 2,959 局（2003–2497 分） | 双方 5 pick + ban + 胜负；登录态失效需续爬 |
| 营地大盘榜单 | 94 英雄，每日 | 全段位 / 巅峰1350+ / 顶端排位 / 赛事，每榜 Top10 |
| 91m 对位表 | 巅峰千强，n≥200 | 同分路好打/难打 + 样本量 |
| 官网英雄关系 | 134 英雄 × 6 条 | 最佳搭档 / 压制 / 被压制 + 官方理由 |
| 官网能力条 | 134 英雄 | 生存/攻击/技能/上手难度（0–100） |
| 玩家 BC 基线 | 102 局 | 行为克隆，`scripts/train_bc_player.py` |

> 个人对战记录不进本仓库（`.gitignore` 已忽略 `data/external/camp_player/*`）；巅峰千强原始数据见 §5.3 私有存储。

<a id="toc-32"></a>

## II.3 研究问题（D1–D6）

### D1 大盘阵容价值模型 —— 最大块

其余多数结论的地基：实时优劣势、演化曲线、增益归因、复盘评分、阵容模拟器都依赖它。

- **D1.1** V 怎么定义、`P(win)=sigmoid(a+b·V)` 的 AUC 能到多少？（KPL 对照 0.80）
- **D1.2** 英雄强度口径：pick_rate / ban_rate / win_rate / tRank 哪个最预测胜负？
- **D1.3** 信号时效性：赛事 lag1 AUC 0.811→lag2 0.557，大盘的衰减曲线是什么？
- **D1.4** 局势随 BP 阶段怎么演化，哪个阶段信息量最大？（阶段分 head）
- **D1.5** 边际增益是否成立，还是 sigmoid 饱和？
- **D1.6** 大盘价值模型 vs KPL 价值模型差异在哪？

### D2 大盘 BP 决策规律

玩家 ban/pick 的规律、以抢代 ban、对手下一手预测、分路分配——回答"大盘上大家怎么 BP"。

### D3 组合与克制（KPL + 大盘双来源）—— 重点

- **D3.1** KPL 高频 × 高胜率固定搭配 → KPL 组合库（职业高手打出来的组合是真组合）
- **D3.2** 大盘组合库（只做频率 / 知识库，不算胜率）
- **D3.3** KPL 克制关系挖掘，与官网关系交叉验证（职业克制关系当作真知识）
- **D3.4** **迁移性**：同一组合 / 克制在 KPL vs 巅峰赛的表现差异，分层标注哪些能用在普通玩家局
- **D3.5** 91m 对位表的稳定性与预测力验证

### D4 大盘 Meta 动态

漂移速度（按天 or 按周）、分路强度榜的分段差异、"当前强势英雄"的最稳健口径。

### D5 玩家英雄池与分路

池子分布、覆盖度与胜率关系、池子被针对后的应对。

### D6 三种 BP 顺序状态机 —— 工程先行

巅峰千强（3+2）与排位（同时 ban5）两套状态机实现；BP 顺序本身是否影响决策质量。

<a id="toc-33"></a>

## II.4 研究区与进度

全部研究在独立目录 [`dapan_bp/`](dapan_bp/) 内进行（物理隔离、不改 KPL 侧；规则见 [CONSTITUTION.md](dapan_bp/CONSTITUTION.md)）。
多轮深挖：D1–D9 第一批 + D10–D13 第二批（负结果逐条追因，含两处重大结论纠正）：

| 线 | 主题 | 状态 | 核心结论 |
|---|---|---|---|
| D1 | 大盘阵容价值模型 | ✅ | 阵容 AUC 0.51 无信号（稳健结论） |
| D2 | BP 决策规律 | ✅ | 顺序 100% 固定；ban 与 KPL 中强相关；追热度不追强度 |
| D3 | 组合与克制迁移（重点） | ✅ | 79 组合/20 克制 **0 个可直接迁移**；组合信号为零 |
| D4 | Meta 动态 | ✅ | pick_rate 是强势口径(ρ0.947)，单英雄胜率是噪声 |
| D5 | 玩家英雄池 | ✅ | 身份可识别（D7），赛前分数不可识别 |
| D6 | BP 顺序状态机 | ✅ | 7,666 局回放全过，12 单测通过 |
| D7 | 实力主轴深化 | ⚠️部分作废 | masterScore 是赛后分；"真值 0.60" 被 D11 推翻 |
| D8 | 下一手预测升级 | ✅ | 阶段专用模型 Top1 6.28%→10.49%；D13 外验证部署式 ~10.3% |
| D9 | 负结果口径审计 | ✅ | 更正 D3 统计误判；KPL lift 29% 由 Elo 解释 |
| D10 | ban 共识形成 + 逐日稳定性 | ✅ | ban 是静态常识（日波动 100% 采样噪声）；跟热度不跟强度；无 KPL 传导 |
| D11 | 抓取批次偏差归因 | ✅ | **"实力主轴"整条作废**：是抓取偏胜方+阵营符号循环论证，真实赛前信号≈0.51 |
| D12 | KPL→大盘战术时间扩散 | ✅ | **无时间传导**（lag 置换 p=1.00），水平上反向 corr=−0.727 |
| D13 | 下一手外验证 + 信息上界 | ✅ | 外窗 9.04%（扩训练 10.26%），10% 可信；44–47pp 缺口源于缺执行者身份 |
| D11补 | KPL 教练思维行为克隆 | ✅ | 给定 BP 前缀预测教练下一手：Top1 20.19%/Top3 38.89%（基线 5.08%） |
| D14 | 教练命中率提升 | 进行中 | 扩特征 + 严格 holdout，把 Top1 20% 往上推 |
| D15 | 三层 BP 推荐原型 | 进行中 | ban 建议 / pick 建议 / 克制调整三层，用 KPL 真实局示例 |

> **当前总判断**：阵容结构与"实力"在现有数据里都无可信赛前胜负信号（≈0.51）；稳健的是行为规律（BP 顺序 100% 固定、ban 静态共识、追热度不追强度）与负结果（KPL 组合/克制静态不可迁移 0/79、动态无传导）。
> **新方向（第三阶段）**：项目重新定义"BP 优势"为"像 KPL 教练那样选阵容 + 克制对面"（决策风格模仿，非胜率）。D11 补充证教练风格可学（Top1 20%/Top3 39%），D14/D15 正在提升命中率并搭推荐原型。

**成果入口**：[综合报告](dapan_bp/reports/SYNTHESIS_PHASE1.md) · [发现账本](dapan_bp/findings/LEDGER.md) · [研究区导航](dapan_bp/README.md) · [第三阶段任务板](dapan_bp/docs/TEAM_BOARD_PHASE3.md)

---

> **第二部分边界**：本仓库只产出研究结论、数据、模型、报告；产品形态 / UI / 交互 / 包装在另一个项目，从本仓库取结论。详细问题清单、方法与产物映射见 [docs/dapan_bp_research_plan.md](docs/dapan_bp_research_plan.md)。

---

<a id="toc-35"></a>

## II.5 数据可视化 / Visual Summary

> 第一部分已有完整[图集](#toc-3),第二部分此前只有文字与表格。下面六张图由
> [`scripts/build_dapan_figures.py`](scripts/build_dapan_figures.py) 直接从
> `dapan_bp/findings/*.json` 生成,**数字与结论同源,不手工填数**。
> The KPL track has a full figure gallery; the Dapan track previously had none.
> These panels are generated directly from committed findings JSON files.

![大盘 BP 研究关键结论六图:阵容无信号 / 下一手外窗 / 教练模仿 / ban 共识 / 前向外验证 / 胜率信号](docs/figures/dapan_findings_overview.png)

| 面板 | 结论 | 数据源 |
|---|---|---|
| (a) | 大盘阵容价值 AUC **0.5107** [0.4875, 0.5348],跨过 0.5 的噪声线;玩家个人实力 AUC **0.642** 才是真信号 | `D1_summary.json` |
| (b) | 下一手预测:基线 5.81% → 冻结模型外窗 **9.04%**,扩训练后 10.26%,窗内 10.49%;外窗没有可信增益 | `D13_summary.json` |
| (c) | 教练风格模仿:Top-1 20.19% → **20.96%**(+0.77pp*),Top-3 38.89% → **39.81%**(+0.92pp*) | `D14_summary.json` |
| (d) | ban 相邻日 ρ=0.8644 落在噪声 95% 带 [0.759, 0.919] 内(百分位 0.52)→ 静态常识,不是共识形成过程 | `D10_summary.json` |
| (e) | 前向外验证 Top-3:阶段策略 19.53%、分路策略 19.42% 最好,KPL 组合迁移仅 6.74% | `D20_forward_validation.json` |
| (f) | 胜率信号只在巅峰千强分段(AUC 0.570),去掉头部英雄后回落到 0.489;其他分段≈0.5 | `D22_signal_anatomy.json` |

单图 / Standalone:
[胜率信号分段对比](docs/figures/dapan_signal_auc.png) ·
[前向外验证策略对比](docs/figures/dapan_forward_validation.png)

> 复现:`python scripts/build_dapan_figures.py`。所有图均标注数据来源与生成脚本。
> Reproduce with `python scripts/build_dapan_figures.py`; every panel is data-sourced.

---

<a id="toc_appendix"></a>

## 项目导航 / Repository navigation

### 研究成果 / Research outputs

- [总览技术报告大纲 + 证据映射表](docs/papers/beyond_imitation_outline.md) —
  *Beyond Imitation* 的章节结构与 33 条逐主张证据映射;每条标 `supported / marginal / negative / open` 并附来源与数字。
- [HoKDraftBench v0 评测协议](docs/benchmark/HoKDraftBench_v0_protocol.md) —
  十任务分层(公开行为保真度 / 受限评估 / 非计分开放问题)、统一切分与防泄漏规则、提交 schema 与路线图。
- [T01/T02 内部基线结果](docs/benchmark/HoKDraftBench_v0_baselines.md) —
  按 v0 口径跑出的下一手 Ban/Pick 基线(四个 scorer、双 seed、聚类 bootstrap),**内部结果,非公开榜单**。
- [深度评测报告](docs/benchmark/HoKDraftBench_v0_deep.md) —
  T01/T02/T03(真自回归 rollout)4 seed 基线 + P2 T04/T05/T10 稳健性,含 Holm 校正与 worst-group 护栏。
- [算法全谱系](docs/benchmark/HoKDraftBench_v0_spectrum.md) — 37 个已注册算法在同一决策集下的对照。
- [T03 学习类替身](docs/benchmark/HoKDraftBench_v0_learned_rollout.md) —
  `masked_bc` / `listnet_hero_id` / `behavior_transformer` 在 free-running rollout 下的对照。
- [真顺序 forward T03](docs/benchmark/HoKDraftBench_v0_forward.md) —
  2026-11 官方 `bp_list` 保序语料,无重建伪影。
- [泄漏与 as-of 消融](docs/benchmark/HoKDraftBench_v0_ablation.md) /
  [lag 连续谱](docs/benchmark/HoKDraftBench_v0_lag_spectrum.md) — 同期快照回写与 lag 谱的自检。
- [T03 复利误差](docs/benchmark/HoKDraftBench_v0_compounding.md) /
  [序列指标 CI](docs/benchmark/HoKDraftBench_v0_sequence_ci.md) — teacher vs free 分解与聚类 bootstrap CI。
- [未来数据不变性审计](docs/benchmark/HoKDraftBench_v0_future_invariance.md) — 全 37 算法逐算法复核 as_of 纪律。
- [功效与 MDE](docs/benchmark/HoKDraftBench_v0_power.md) — 聚类配对检验能分辨的最小效应。
- [窗口稳健性](docs/benchmark/HoKDraftBench_v0_window_robust.md) — 6 个月窗口的结论泛化。
- [T10 peak 异常审计](docs/benchmark/HoKDraftBench_v0_peak_anomalies.md) — 多玩家视角重复上报的发现与修复。
- [受限层与开放问题仪器自检](docs/benchmark/HoKDraftBench_v0_restricted_open.md) —
  T06 服务器模拟 + T07/T08/T09 非计分闸门。

复现入口:`scripts/run_hokdraftbench_deep.py`(P1+P2 主运行)、
`scripts/run_hokdraftbench_spectrum.py`(全谱系)、
`scripts/validate_hokdraftbench_submission.py --freeze`(golden hash 快照,
见 `reports/hokdraftbench_v0/golden_hashes.json`)。

> 以上均为**草案与内部产物**:大纲不是论文成稿,协议**不表示数据集已发布或排行榜已上线**;
> 数字仅为行为保真度,不是胜率或决策质量。数据授权状态一律记为 `TBD / 需确认`。
> All are drafts / internal only; no dataset or leaderboard is live; all numbers are behavioural fidelity.

- [目录规范](PROJECT_STRUCTURE.md) — 顶层目录职责与归档约定
- [版本记录](CHANGELOG.md) — 研究里程碑摘要
- [许可](LICENSE) — MIT License

LLM 相关功能使用标准 OpenAI 兼容环境变量：`LLM_API_KEY`（或 `OPENAI_API_KEY`）、
`LLM_BASE_URL`、`LLM_MODEL`。LLM features use standard OpenAI-compatible environment
variables: `LLM_API_KEY` (or `OPENAI_API_KEY`), `LLM_BASE_URL`, `LLM_MODEL`.
