# 不完全信息扩展式博弈求解 (CFR/regret 家族) — KPL BP 调研

| 名称 | 年份 | 出处(短) | 核心 | 与BP的映射 | 关键条件 | CPU/数据局限 |
|---|---|---|---|---|---|---|
| Regret Matching (RM) | 2000 | Hart & Mas-Colell, Econometrica 68(3), doi:10.1111/1468-0262.00153 | 动作概率∝正累计后悔；no-regret ⇒ 经验分布→CE | 每个信息集对~100英雄做分布；20个选禁步=决策节点；离线胜负作效用 | 需要每动作效用反馈；零和/一般和均可；无反事实估计则失效 | O(T·A)，纯NumPy；稀疏胜负标签下每动作样本不足；收敛到CE非NE |
| CFR | 2007 | Zinkevich et al., NIPS 2007, [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2007/hash/08d98638c6fcd194a4b1e6992063e944-Abstract.html) | 各信息集在反事实(可达性加权)效用上跑RM；平均策略→NE | 隐藏对手阵容定义信息集；20步反向传递；BO3/5/7给根博弈终局收益 | 完美回忆、已知规则/收益、2p零和；仅观测已执行动作则失效 | 全树遍历O(\|I\|·A)；100动作×20步信息集爆炸；必须抽象或采样；O(1/√T) |
| MCCFR | 2009 | Lanctot et al., NIPS 2009, [proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2009/hash/00411460f7c92d2124a67ea0f4cb5f85-Abstract.html) | 采样轨迹(外部/结果采样)得无偏反事实后悔估计+重要性权重 | 每轮采样一条BP序列；每个选禁节点外部采样避免枚举100英雄 | 需模拟器与可达概率；离线有偏日志未校正则失效 | 每样本~20步，4c/8t可行；100路分支方差大，需海量rollout；结果采样方差爆炸 |
| CFR+ | 2014 | Tammelin, arXiv:1407.5042, [arxiv.org](https://arxiv.org/abs/1407.5042) | RM+(负后悔清零)+交替更新+当前/平均策略混合；比CFR快一个量级 | 后悔≤0的英雄永久置零；BO3-5-7交替蓝红方；部署平均策略 | 2p零和最强表格基线；需完整反事实值；函数逼近下优势减弱 | 遍历成本同CFR、内存更低；噪声收益敏感、小数据过拟合 |
| NFSP | 2016 | Heinrich & Silver, arXiv:1603.01121, [arxiv.org](https://arxiv.org/abs/1603.01121) | 虚拟自博弈：RL最佳应对网络+监督平均策略网络，η混合 | 对策略池训练20步BP最佳应对；对局时用监督平均网络 | 仅需bandit反馈、无需模型；论文显示普通RL会发散，必须虚拟混合 | 双torch网络+replay，CPU可行但样本饥渴；平均网络滞后；η敏感；小数据差 |
| PSRO / Pipeline PSRO | 2017 / 2020 | Lanctot et al. arXiv:1711.00832; McAleer et al. arXiv:2006.08555, [arxiv.org](https://arxiv.org/abs/2006.08555) | 迭代加入对混合策略的RL最佳应对；实证博弈上求Nash元策略；P2SRO分层流水线 | 每个oracle=一条20步BP策略；BO3-5-7英雄池策略构成元博弈；4 worker对应流水线层 | 需紧凑策略与可靠评估；P2SRO证明DCH/Rectified PSRO即使小博弈也不收敛 | N次RL训练+ payoff矩阵O(N²) rollout；100动作拉高oracle成本；需Nash元求解器 |
| DCFR | 2019 | Brown & Sandholm, arXiv:1809.04040 (AAAI 2019), [arxiv.org](https://arxiv.org/abs/1809.04040) | 正/负后悔分别按(α,β,γ)折扣并对迭代重加权；乐观RM，实测优于CFR+ | 同一20步信息集树；折扣陈旧英雄偏好，更快遗忘KPL版本/meta变化 | 2p零和、完美回忆；兼容剪枝与采样；论文中在所测扑克全部胜过CFR+ | 表格成本同CFR，需多存加权后悔；超参敏感；无BP证据；偏向后期迭代 |
| DeepCFR | 2019 | Brown et al., arXiv:1811.00164 (ICML 2019), [arxiv.org](https://arxiv.org/abs/1811.00164) | 用神经网络逼近后悔/策略，训练于遍历得到的反事实值；优势网与策略网分离 | 小MLP把隐藏状态+英雄mask映射到各步优势；短rollout，CPU torch可跑 | 信息集多到无法表格化且有模拟器时有效；数据少/特征弱则失败 | 扑克需10⁶–10⁷次遍历，缩减BP或需10⁵；目标分布漂移；既有特征工程失败→高风险 |
| DREAM | 2020 | Steinberger et al., arXiv:2006.10410, [arxiv.org](https://arxiv.org/abs/2006.10410) | model-free深度后悔最小化+优势baseline；无需完美模拟器；2p零和→NE，其余→EFCCE | 直接从KPL轨迹学习；每步对100英雄做优势baseline；易扩展多智能体 | 无游戏模型也可；需完美回忆与充分探索；主要在扑克验证 | 策略+baseline双网，遍历少于DeepCFR；需大量采样对局；实现复杂、方差高；无BP验证 |
| IREG-PRM+ (predictive RM+) | 2025 | Zhang, Anagnostides & Sandholm, arXiv:2510.04407, [arxiv.org](https://arxiv.org/abs/2510.04407) | 尺度不变预测RM+：平均迭代O(1/T)、最佳迭代O(1/√T)；CFR版IR-PCFR+ | 20步每步直接替换RM+；无参数；与折扣/乐观变体做廉价消融 | 理论保证限2p零和完美回忆+full-reach；尚无BP规模实证 | 表格O(A)/信息集，CPU开销可忽略；2025预印本；稀疏噪声胜负下预测收益可能消失 |

## recommended_shortlist

1. **CFR+** — 最稳的表格基线；先在缩减博弈上验证收益/胜负模型是否正确。
2. **MCCFR (外部采样)** — 4c/8t 下 100英雄 × 20步唯一可信路径。
3. **DCFR** — 有原则的折扣变体；与 CFR+ 并行跑，作为廉价对照消融。

## family_notes

- 数学：RM族外部后悔O(√T)；CFR把总后悔界定为各信息集后悔之和，2p零和平均策略可利用度~O(1/√T)；最后迭代收敛需预测/正则(PRM+, RTCFR, Reg-CFR)。
- 100动作×20步的信息集空间约100²⁰；任何算法都绕不开抽象或采样，先做收益模型校验再谈算法。
- 负面结果：P2SRO论文给出DCH与Rectified PSRO即使小博弈也不收敛；NFSP论文记录普通RL发散；Robust Deep MCCFR (arXiv:2509.00923) 发现神经MCCFR组件效果随规模变化且存在交互，但其arXiv备注自承数值解读有误。
- 既有特征工程负结果是反对直接上DeepCFR/DREAM类网络的强证据；先表格后深度。
- 条件消融顺序：(1)校验胜负收益模型；(2)5–10英雄缩减博弈比较RM+/CFR+/DCFR/IREG-PRM+；(3)全CFR收敛后再加外部采样；(4)表格见顶且离线轨迹>10⁵才试深度。
- 近期补充：PDO (ICML 2023, arXiv:2304.10498) 把XDO的指数样本复杂度降为多项式，适用于BO3-5-7双预言机元求解；WEVA (2026, arXiv:2605.10900) 用10轮CFR预热+k-means++抽象声称最高降80%可利用度，未复现，仅作消融。
- 部署：先用NumPy表格版；torch仅在有证据后引入；评估要报对最佳响应的可利用度，不能只看胜率。
- 来源说明：URL经arXiv/NeurIPS直接抓取核对；web_search因API余额不可用，Hart & Mas-Colell仅以DOI引用。
