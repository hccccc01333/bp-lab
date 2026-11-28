# 08 博弈论与数学工具 (Game Theory & Mathematical Tools)

> KPL BP: 20 sequential decisions, BO3/5/7 global BP, ~100 heroes, imperfect information, CPU 4c/8t 16GB, offline data. Skeptical survey; years 2021-2026 plus older classics still used as baselines.

| 名称 | 年份 | 出处(短) | 核心 | 与BP的映射 | 关键条件 | CPU/数据局限 |
|---|---|---|---|---|---|---|
| CFR / CFR+ (regret matching+) | 2007 / 2014 | Zinkevich NIPS 2007; Tammelin 2014; formal: Brown & Sandholm arXiv:1809.04040 | RM+: Q(I,a)=max(0,Q+r), σ∝Q⁺; r^t(I,a)=π₋ᵢ^t(I)[u(I,a)−u(I)]; 平均策略按 πᵢ^t(I) 加权; 交替更新 | infoset I = 可见BP前缀(ban/pick, 方, 回合, 局号); action = 合法英雄; 终局 u = 系列赛胜率; σ̄ 即部署蓝图 | 需 2p zero-sum、perfect recall、可靠胜率预言; 小英雄抽象集上有效; 收益表有偏或队内私有信息则失效 | 表格 O(numI·numA)/遍历; 100^20 全树不可行; CPU 仅当 numI<1e6; 仅离线 |
| Discounted CFR (DCFR) | 2019 AAAI | Brown & Sandholm, arXiv:1809.04040 | DCFR_{α,β,γ}: 正 regret × t^α/(t^α+1), 负 regret × t^β/(t^β+1), 平均策略权重 (t/(t+1))^γ; 默认 α=3/2,β=0,γ=2; CFR+ = DCFR_{∞,−∞,2} | 同 CFR 的 infoset; 折扣抑制早期灾难性 ban 与后期噪声; σ̄ 直接上线 | 当存在极差动作(坏ban)时收益最大; β=0 失去负 regret 剪枝兼容, 需剪枝用 β=0.5 | 复杂度同 CFR, 经验迭代数少于 CFR+; 表格内存; 100 英雄仍需抽象/采样 |
| Monte Carlo CFR (external sampling) | 2009 | Lanctot et al., NIPS 2009 (无已验证开放URL) | 采样对手/机会动作, 对更新方枚举全部动作; r̂^t(I,a)=(1/q(z))·π₋ᵢ^t(I)·[u(z∣I→a)−u(z)]; baseline 降方差 | 应对 ~100^20 树: 每手按隐藏类型一致采样对手动作, 枚举己方英雄, 终局用 rollout 胜率 | 仅当 q(z)>0 无偏; 需生成式 rollout 对手; win-rate 数据稀疏则失效 | 每访问 infoset 采样1终局; O(T·20·100); 方差 ∝1/q, 低预算高方差; 16GB 限表大小 |
| Deep CFR / Deep (Predictive) DCFR | 2019 / 2025 (AAAI 2026) | Brown et al. arXiv:1811.00164 (ICML 2019); Xu et al. arXiv:2511.08174 (AAAI 2026) | 优势网络拟合采样反事实优势(MSE), 独立策略网络, reservoir buffer; Predictive DCFR 加 value-net baseline + discount/clip 模拟 DCFR | MLP(前缀,英雄id,角色) → ~100 英雄优势; 跨 infoset 摊销; 策略头输出 BO3/5/7 pick 分布 | 仅当表格不可行且英雄特征可泛化; 需大量遍历; 离线数据少或 meta 漂移则失效 | 2-3 层 MLP CPU 可行, 成本在采样; reservoir ~1e6; 函数逼近使收敛保证失效 |
| PSRO / Pipeline PSRO | 2017 / 2020 | Lanctot et al. arXiv:1711.00832 (NIPS 2017); McAleer et al. arXiv:2006.08555 | 维护策略集 Π; U_{ij}=u(πᵢ,πⱼ); BR oracle 用 RL; 元策略 = Nash LP/replicator; 迭代至可利用度低; Pipeline 并行 oracle | 每个 π = 完整 20 手 draft 策略(含 BO3/5/7 边路规则); BR=minimax/DDQN; 元 Nash 混合蓝图应对对手池 | 需小而多样的策略池与准确 U; 2p zero-sum 元 LP 可解; BR 噪声或池坍缩则失效 | oracle=离线 self-play; 元 LP 仅 Π 规模平方; Pipeline 适配 4 核; U 估计噪声主导 |
| Double Oracle / Fictitious Play | 1951 / 2003 | Brown 1951; McMahan et al. AAMAS 2003 (无已验证开放URL) | FP: σ⁻ⁱ_t=(1/t)Σ_{s<t} BR 频率; 对经验均值做 BR; DO: 将 BR 加入受限博弈直到 BR 增益 ≤ε, 每轮解受限 Nash | 每个纯策略 = 一个 draft 蓝图; 对既往蓝图均匀混合做 BR; BO 系列赛元博弈廉价基线 | 小策略集 + 精确 BR; zero-sum 收敛; FP 收敛 O(t^{−1/2}), general-sum 可循环 | Π 规模平方 矩阵, CPU 极廉价; 100 英雄必须蓝图 restriction; 近似 BR 失保证 |
| Quantal Response Equilibrium (logit) | 1995 | McKelvey & Palfrey, GEB 10(1):6-38 (无已验证开放URL) | πᵢ(a∣I)=exp(λ Qᵢ(I,a))/Σ_{a'}exp(λ Qᵢ(I,a')); Q 由他人 logit 策略计算的不动点; λ=0 均匀, λ→∞ Nash | 用离线 draft 日志 MLE 拟合各选手/BO 阶段的 λ; 预测对手有界理性 pick 分布; 可作 CFR/PSRO 的软 oracle | 失误需为噪声理性; λ 需足量数据可辨识; 系统性高估英雄强度则失效 | softmax + 少量不动点迭代, CPU 极廉价; 无均衡选择; QRE≠Nash; λ 可能吸收与特征工程相同的偏差 |
| Correlated / extensive-form correlated equilibrium | 1974 / 2023-24 | Aumann JME 1:67-96 (1974); Zhang, Cheng & Conitzer arXiv:2412.16934 (EC 2023); 复杂度 arXiv:2406.02357 | 中介抽 s~p; 约束 Σ_s p(s)[uᵢ(s)−uᵢ(s∣sᵢ→a)]≥0 ∀偏离 a; sequence-form 变量 x_s 的 LP; EFCE 加时序一致偏离 | 公共信号协调 5 名队友 pick; 约简英雄集上 sequence-form LP 得 BO5 相关性 draft 计划 | 需真实公共信号(队内可见、对手不可见); 信号泄漏或队伍无法承诺则无意义 | LP 变量≈numI·numA; 约简博弈 CPU 可解; 全树不可行; 最优 EFCE 一般难 (arXiv:2406.02357) |
| POMDP DP / POMCP (belief planning) | 2008 / 2010 | Kurniawati et al. AAAI 2008; Silver & Veness NIPS 2010 (无已验证开放URL) | b'(x')∝O(o∣x',a)Σ_x b(x)T(x'∣x,a); PBVI 在可达 belief 点回代 V; POMCP=历史上的 MCTS + 粒子滤波 | 隐藏 x = 对手偏好英雄集/秘密阵容; 每次 pick-ban 为观测; 20 手 belief rollout; 终局胜率 | 需准确 T 与 O; 少量离散隐藏类型有效; 类型空间巨大/连续或 O 误设则失效 | 1e3-1e4 粒子, O(N·numA)/步, CPU 可行; 粒子退化, 100 英雄 belief 组合爆炸; 宜作诊断非部署 |
| Potential games / mean-field games | 1996 / 2007 | Monderer & Shapley GEB 14:124-143; Lasry & Lions J. Math. Japan 2:79-106 (无已验证开放URL) | 势博弈: uᵢ(aᵢ,a₋ᵢ)−uᵢ(aᵢ',a₋ᵢ)=Φ(aᵢ,a₋ᵢ)−Φ(aᵢ',a₋ᵢ), 最佳响应上升 → 纯 NE; mean-field: ∂_t v+H(x,∇v,m)=0 耦合 m | 令 Φ=团队胜率+协同项; 5 人最佳响应得稳定阵容; mean-field m = 对手蓝图总体用于 BO meta | 仅同利益团队精确; 角色效用异质则 Φ 不存在; mean-field 需大量可交换对手 | 势检查 O(numA), 坐标上升廉价; mean-field 小网格定点 CPU 可行; 一般 5 人队非势博弈, 无 BO 保证 |

## recommended_shortlist

1. **DCFR (α=3/2, β=0, γ=2) + external-sampling MCCFR**, 在 10-20 英雄约简抽象上: 数学严谨、CPU 廉价、直接产出 20 手 BP 策略; 先做 exact payoff 与 Monte Carlo payoff 对照。
2. **Quantal Response Equilibrium (logit λ 拟合离线 draft 日志)**: 最便宜的严谨基线, 检验"有界理性噪声"能否解释先前特征工程负结果; 与普通 logit 对照。
3. **Pipeline PSRO**, 在少量完整 draft 蓝图池上: 覆盖 BO3/5/7 global BP 的 meta 对抗, oracle 可并行到 4 核; 先测池大小与 U 估计噪声敏感性。

## family_notes

- **Bayesian games**: Harsanyi 类型 θᵢ = 隐藏英雄偏好集; BNE 条件 σᵢ(a∣θᵢ) ∈ argmax_{σ'} E_{θ₋ᵢ}[uᵢ(σ', σ₋ᵢ(θ₋ᵢ)) ∣ θᵢ]; 映射到对手隐藏 BP 意图, 但类型空间随 ~100 英雄组合爆炸, 只能用少量离散类型。
- **Signaling**: pick 顺序即信号; 分离均衡需 E[u∣pick, θ] 随 θ 单调且单交叉; 若低成本类型可无成本模仿, 只剩 pooling, 信号无信息量——BP 里 ban/pick 顺序常属后者。
- **Mechanism design**: KPL BP 规则外生给定, 揭示原理/机制设计不能改规则, 只能预测对手类型报告; 优先级低于均衡求解与对手建模。
- **负结果(关键)**: ICLR 2026 arXiv:2502.08938, >7000 次运行/5 个博弈, 发现 FP/DO/CFR 类 DRL 未超过通用 PPO; 不要预设 CFR 系必胜, 必须把 PPO 作为同级基线。
- **负结果(理论)**: CE 近似复杂度下界 arXiv:2406.02357; 神经 CFR/函数逼近使遗憾界与可开发度保证失效; 早期特征工程已失败, 不应再加特征而应先做无特征均衡基线。
- **条件消融顺序**: (1) CFR+ vs DCFR(α,β,γ) on abstraction, exact vs MC payoff; (2) QRE λ vs plain logit; (3) PSRO 池大小与 BR 噪声; (4) BO3/5/7 边路规则扰动; 每步报告 exploitability 与对人类日志的 log-likelihood。
- **CPU/数据**: 保持 numI<1e6、MLP ≤3 层、reservoir <1e6; 4c/8t 上遍历采样是瓶颈而非网络; 离线数据不足以辨识 100 英雄×20 手的收益表, 用约简英雄集 + 层次抽象。
- **结论**: 该家族最可部署的是 DCFR+MCCFR(表格/小网络)与 QRE; PSRO 适合 BO meta 但受 U 噪声限制; EFCE/mean-field/mechanism 在此阶段只作诊断与理论参照, 不建议先实现。
