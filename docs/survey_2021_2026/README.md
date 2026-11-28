# 2021–2026 BP 相关算法全景综述（工业研究用）

> 2026-11-20。10 个 agent 并行扫描 10 个算法族，约 100 个方法（含仍在用的老基线）。
> 这是**工业选型的地图**，不是论文综述；每个算法族的详细表格与出处在下列分文件中。
> 与本项目已有结论的对照见 `docs/bp_research_program.md`；形式化见 `docs/bp_math_foundations.md`。

**核验说明**：本轮 `web_search` 因供应商 HTTP 402（额度）不可用，所有链接由 agent 用 `web_fetch`
直连 arXiv / Crossref / DOI / 官方文档核验；少数未能直连的（如 OpenReview 受机器人校验）
已在对应分文件标注。因此这是**聚焦且可溯源的短名单，不是全量穷尽**。

---

## 1. 十族地图与优先短名单

| # | 算法族 | 分文件 | 首选（先实现） |
|---:|---|---|---|
| 01 | 不完全信息扩展式博弈求解（CFR/后悔匹配） | [01_imperfect_info.md](01_imperfect_info.md) | CFR+ → MCCFR（外部采样）→ DCFR |
| 02 | 多智能体 RL 与对手建模 | [02_marl.md](02_marl.md) | DRON 式对手嵌入 → BC 预热 MAPPO → PSRO-lite |
| 03 | 单智能体策略优化与深度 RL | [03_policy_rl.md](03_policy_rl.md) | Masked PPO → IQL → Discrete SAC |
| 04 | 规划与搜索（MCTS/AlphaZero 系） | [04_planning.md](04_planning.md) | PIMC/确定化 → Gumbel MCTS → ROSMO（替代 MuZero Unplugged） |
| 05 | 价值估计与离线 RL | [05_value_offline.md](05_value_offline.md) | 离散 IQL → 离散 CQL → TD3+BC |
| 06 | 模仿学习 / 序列模型 / listwise 排序 | [06_imitation.md](06_imitation.md) | Masked BC → ListNet → Behavior Transformer |
| 07 | 组合优化 / 运筹 / 组合 bandit | [07_combinatorial.md](07_combinatorial.md) | CP-SAT → Bandits with Knapsacks → 次模贪心 |
| 08 | 博弈论与数学工具 | [08_game_math.md](08_game_math.md) | DCFR+MCCFR（约简抽象）→ QRE → Pipeline PSRO |
| 09 | 电竞 BP 领域系统与竞品 | [09_domain.md](09_domain.md) | JueWuDraft-lite → Orderless 阵容胜率 → ISMCTS+patch 重校准 |
| 10 | 评测 / OPE / 鲁棒性方法论 | [10_eval_ope.md](10_eval_ope.md) | 配对/分块 bootstrap → FQE → cross-fitted DR（有前置条件） |

---

## 2. 跨族综合：不是"哪个最强"，而是"哪个在什么条件下成立"

### P0 — 必须跑的基线（便宜、可审计、隔离变量）

1. **Uniform-legal / meta-prior / recent-window frequency**：三者已经在统一 harness 里实现
   （`src/kplbp/bench/algorithms.py`）。它们不是凑数——本项目最稳的正面发现就是"近期窗口 >
   全历史"，频率基线必须先被击败。
2. **Masked BC / ListNet**：列表级目标 + 英雄 ID 端到端表示，直接检验"手工特征饱和"之后
   表示学习是否还有空间（族 06）。
3. **CP-SAT / ILP 阵容优化**：编码全局 BP + 20 手约束，输出可审计；注意它只能优化给定的
   价值模型，**必须把价值模型与优化器分开消融**（族 07，本仓库已有 `src/kplbp/optimizer.py`）。
4. **系列赛胜率 DP**：`src/kplbp/env/series_value.py` 已有闭式解测试；它是**正确的长期价值口径**，
   但输入的主代理胜率不可信，只作机制检验（族 08、09）。
5. **配对/分块 bootstrap 置信区间**：这是尺子，不是算法；没有它任何横评结论都不可信（族 10）。

### P1 — 高价值、需要实现与对照

| 算法 | 为什么值得 | 前置条件 / 风险 |
|---|---|---|
| **CFR+ / MCCFR（外部采样）** | 唯一有 Nash 收敛保证的族；先在 5–10 英雄约简博弈上验证收益模型 | 100 英雄 × 20 步信息集约 100²⁰，必须抽象/采样；需 counterfactual reach |
| **DRON 式对手嵌入** | 最便宜可落地：离线日志 → 潜在对手类型 → 条件化策略 | 对手风格需稳定可观测；否则辅助损失反噬 |
| **Masked PPO + BC 预热** | 最稳健的 on-policy 基线，draft 模拟便宜 | 终局奖励信用分配跨越 ~20 步 × BO；需密集 shaping 或 league；4c 吞吐是瓶颈 |
| **离散 IQL / CQL** | 正经利用离线日志、不查询 OOD 动作；给保守价值下界 | 行为支撑内继承获胜 draft 偏差；α/τ 敏感；Q 值不是校准概率 |
| **PIMC / Gumbel MCTS** | 低 sim 预算下唯一可信的搜索路线 | PIMC 有策略融合；Gumbel 保证要求 Q 准、先验全支撑；需 torch 移植 |
| **QRE（量化响应均衡）** | 最便宜的严谨"有界理性"检验，可解释意图歧义/特征负结果 | 只有离线日志的 logit 拟合，无因果识别 |

### P2 — 探索性 / 负结果对照（先做便宜版本）

- **NFSP / PSRO / League training**：需要在线 self-play 与大量 rollout；低算力下朴素 league 明确失败
  （TStarBot-X）；只在有保真模拟器时做离线保守版（COffeE-PSRO）。
- **MuZero / EfficientZero / DreamerV3 / Decision Diffuser / LLM Agent**：4c/8t 与 ~2GB 可用内存下
  均为算力陷阱，先作为负结果对照记录，不作为候选。
- **Mean-field games / EFCE / 机制设计**：理论诊断价值高，当前数据与规则下不可部署。
- **QMIX / COMA / MADDPG**：合作奖励、单调性、固定协作者假设与零和 BP 结构错配，只作消融对照。

---

## 3. 文献负结果账本（做深负结果，先尊重已有证据）

| 负结果 | 出处 | 对本项目的含义 |
|---|---|---|
| MuZero Unplugged 的完整 MCTS 在低覆盖/随机/模型不准/低算力下失效；正则化一步 ROSMO 以 5.6% 时间得分 +43% | Liu et al., ICLR 2023, arXiv:2210.05980 | **直接警告**：离线 + 4c CPU 下不要先砸搜索预算；先做 one-step 正则基线 |
| IS-MCTS 内的 UCT 初期逼近 Nash，随后随搜索时间下降、劣于 Nash；Exp3/后悔匹配更好 | Lisy 2014, doi:10.14311/ap.2014.54.0333 | 搜索节点选择不能默认 UCT；需与 regret 选择对照 |
| MuZero 损失在随机环境有反例，样本复杂度指数级 | Jiang 2024, arXiv:2404.09946 | 对手隐藏意图 = 随机性来源，世界模型风险高 |
| >7000 次运行 / 5 个博弈，FP/DO/CFR 类 DRL 未超过通用 PPO | ICLR 2026, arXiv:2502.08938 | **不要预设 CFR 系必胜**，PPO 必须作同级基线 |
| P2SRO：DCH / Rectified PSRO 即使小博弈也不收敛 | McAleer et al. 2020, arXiv:2006.08555 | PSRO 路线需先验证元求解器 |
| LOLA 发散、被高阶利用者击败；SOS/COLA 必要 | Foerster 2017 / Letcher 2018 / Willi 2022 | 对手塑造类算法必须带稳定化变体 |
| 低算力下朴素 league 失败（约 1/100 算力仍无法忠实复现） | TStarBot-X, arXiv:2011.13729 | 不尝试 AlphaStar 级 league |
| 2016 Dota2 仅 draft 特征 69.8%，加特征 + MLP 无显著提升；2024 LoL 工具均未超 50% 胜率 | 族 09 汇总 | 与本项目特征工程负结果同向，领域内也无"胜率魔法" |
| 多数电竞 BP 论文用**同一个胜率模型**既指导搜索又给搜索打分 = 循环论证 | 族 09 | 本项目 V_SEARCH / V_AUDIT 分离是正确做法，必须保持 |

---

## 4. 缺口（综述中没有被任何算法填上的东西）

1. **没有可信的胜负/价值模型**（本项目 AUC 0.61 上限、picks-only 0.49；族 04/05/09 都卡在这里）。
   → 任何"优化长期价值"的算法都在优化噪声。先解决价值可信度，或改用"与教练一致率"作为唯一主指标。
2. **没有公开 KPL 完整 20 手 BP 基准**（族 09）。现有工作多只做 10 选，无全局 BP、无 BO3/5/7 分层。
   → 本项目有条件建立首个标准基准，这是工业资产而非论文贡献。
3. **OPE 结构性不可行**：轨迹 16–20 手连乘，ESS 1–2/165（`docs/eval_ope_conclusion.md`）。
   → 不做在线 A/B 就永远无法测"胜率提升"；FQE / 模拟 rollout 只能作压力测试。
4. **对手隐藏意图/赛马不可观测**：族 01/02/08 的均衡、信念、对手建模方法都依赖可辨识的隐藏类型；
   本项目已证教练指纹 Jaccard 0.12、门控 AUC 0.53–0.58。
5. **算力与数据**：4c/8t、16GB（常仅 ~2GB 可用）、~1万局；深度序列/世界模型/大策略群不在预算内。

---

## 5. 实施顺序（与 `docs/bp_research_program.md` 的条件矩阵对齐）

1. **先跑 P0 全部基线**进统一 harness（已实现 7 个，见 `reports/bench/` 烟测），确认尺子可信；
2. **S5 样本量曲线 + S4 时间窗**：一句话区分"数据不够"与"算法不行"；
3. **族 06 表示学习（BC/ListNet/BeT）与族 03 离线 RL（IQL/CQL）**：直接攻"特征饱和"；
4. **族 01/08 表格博弈（约简英雄集）**：验证收益模型；PPO 同级对照；
5. **族 04 搜索（PIMC/Gumbel）与族 07 组合优化（CP-SAT/BwK）**：只在价值/收益可信后投入；
6. **族 02/10 对手建模与评估基础设施**：贯穿全程，但战略收益待前几步结论。

每一步都必须先写 prereg、锁定判据、记录负结果，再开跑。
