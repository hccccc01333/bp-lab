# 多智能体强化学习与对手建模 (MARL & Opponent Modeling)

用途：KPL BP（20手/局，BO3/5/7 全局BP，~100英雄，多轮不完全信息）。
来源均经 arXiv 页面直接核验；web_search 因 API 余额不足不可用。

| 名称 | 年份 | 出处(短) | 核心 | 与BP的映射 | 关键条件 | CPU/数据局限 |
|---|---|---|---|---|---|---|
| MADDPG | 2017 | [Lowe, arXiv:1706.02275](https://arxiv.org/abs/1706.02275) | CTDE actor-critic：集中 critic 看全部 agent 观测/动作，actor 分散；策略集成抑制非平稳 | 10个选人槽为 agent；集中 critic 覆盖20手状态+BO历史，同时条件于双方 | 需CTDE全局状态、对手近似平稳；对抗非平稳+高维离散动作下失败 | 仅连续物理任务证据；100英雄需Gumbel/argmax松弛；集成倍增算力 |
| COMA | 2017 | [Foerster, arXiv:1705.08926](https://arxiv.org/abs/1705.08926) | 反事实优势 A=Q(s,a)−Σ_a'π(a'\|s)Q(s,a')，单前向pass | 5个选位的功劳分配："若3号位选X"的反事实，跨20手/BO局 | 合作团队奖励且其他 agent 固定；对手自适应会破坏反事实基线 | 反事实假设固定协作者，零和BP违背；原始仅StarCraft微操 |
| QMIX | 2018 | [Rashid, arXiv:1803.11485](https://arxiv.org/abs/1803.11485) | 非负权重混合网络得Q_tot；单调性保证分散argmax一致 | 每槽英雄Q单调聚合为阵容价值，跨BO3/5/7传递 | 英雄贡献单调时有效；反制/非线性组合无法表示（硬约束） | 合作奖励假设与零和BP不符；非单调协同不可检测（见QPLEX/WQMIX） |
| MAPPO | 2021 | [Yu, arXiv:2103.01955](https://arxiv.org/abs/2103.01955); [code](https://github.com/marlbenchmark/on-policy) | PPO+集中value+共享actor；消融显示value norm/clip/种群norm关键 | 每方策略，value覆盖20手+前序局历史；BO变长用masking，rollout便宜 | 稠密奖励+低成本rollout强；去掉norm/clip收益消失；稀疏胜负弱 | On-policy耗样本；纯离线需BC预热；已发表结果为合作非对抗 |
| DRON (对手建模) | 2016 | [He, arXiv:1609.05559](https://arxiv.org/abs/1609.05559) | RNN把对手动作历史编码为潜在类型嵌入，入策略+辅助监督预测下一动作 | 由部分20手及BO历史预测下一ban/pick；嵌入捕获选手风格/绝活，条件化最佳响应 | 对手风格稳定可推断且历史足够；随机/欺骗性对手或未见过类型失败 | 监督+RL小RNN，CPU便宜；离线日志直接提供标注序列 |
| NFSP | 2016 | [Heinrich & Silver, arXiv:1603.01121](https://arxiv.org/abs/1603.01121) | 最佳响应DQN + 自身动作监督的平均策略网络，混合对局，近似Nash | 20手建模为不完全信息扩展式；平均策略给混合首抢/ban；BO为重复博弈 | Leduc/限注扑克近Nash（完美回忆）；100英雄分支需抽象；仅零和 | 需要在线self-play，与纯离线冲突；抽象损失英雄级信息；无BP证据 |
| LOLA / SOS / COLA | 2017/2018/2022 | [1709.04326](https://arxiv.org/abs/1709.04326); [1811.08469](https://arxiv.org/abs/1811.08469); [2203.04098](https://arxiv.org/abs/2203.04098) | 策略梯度加穿越对手预测更新的二阶项以塑造其学习；SOS/COLA修复发散/不一致 | 预判BO局间对手的BP适应，用ban引导其未来选人进入可利用阵容 | LOLA部分博弈发散，SOS/COLA稳定；需可微且已知对手学习规则，对真人队不现实 | 有负面结果：高阶利用者击败LOLA；无小规模玩具博弈外证据 |
| PSRO | 2017 | [Lanctot, arXiv:1711.00832](https://arxiv.org/abs/1711.00832) | 迭代加入对混合策略的深度最佳响应，经验博弈求解Nash/replicator；统一double oracle、fictitious play | BP专家策略群（反法师/保ADC）；最佳响应利用当前混合，元策略跨BO切换 | 元博弈低维且收益准确时有效；收益噪声大或BR学习器不稳时失败 | 默认在线；离线需保守变体；非传递克制需多样性而非Elo |
| League training (AlphaStar / TStarBot-X) | 2019/2021 | [Han, arXiv:2011.13729](https://arxiv.org/abs/2011.13729); [code](https://github.com/tencent-ailab/tleague_projpage) | 主agent+main/league exploiter、优先对手采样、快照、模仿预热、蒸馏 | 历史BP策略联盟；exploiter针对当前弱点；BO采样对手历史风格 | 需廉价rollout与多样联盟；群体太小或无学习进展失败；exploiter比例敏感 | AlphaStar量级巨大；TStarBot-X显示1/100算力忠实复现失败；4c远低于此；非离线 |
| COffeE-PSRO | 2026 | [Nguyen & Wellman, arXiv:2603.00374](https://arxiv.org/abs/2603.00374) | 离线PSRO：量化博弈动态不确定性，偏向低遗憾解，离线专用元求解器 | 最贴合离线KPL日志：无需self-play学BP策略；保守利用避免稀疏日志过拟合 | 日志覆盖对手策略时有效；单一队伍/版本数据下保守性阻断新克制 | 很新未复现；仅在normal-form混合动机博弈验证，未及20步BP |

## recommended_shortlist
1. **DRON式对手嵌入**：离线日志 → 潜在对手类型 → 条件化最佳响应策略；最便宜可落地，直接复用现有数据。
2. **MAPPO + 集中式BP value + 日志BC预热**：最稳健MARL基线；只要草稿模拟器便宜，4c CPU可训。
3. **PSRO-lite / COffeE-PSRO**：小规模最佳响应群 + 元策略，应对非传递克制与BO跨局适应；前提是模拟器保真、日志覆盖足够。

## family_notes
- 20手BP本质是两人零和不完全信息扩展式博弈，内含队伍协同子问题，非标准合作MARL。
- 因此 QMIX/COMA/MADDPG 结构性错配（合作奖励、单调性、固定协作者基线），只宜作对照消融。
- 正统路线：对手建模（DRON）+ 群体/最佳响应/self-play（NFSP、PSRO、league）。
- 负面结果：LOLA发散且被高阶利用者击败，必须用SOS/COLA；TStarBot-X证实低算力朴素league失败。
- 负面结果：QMIX无法表示非单调反制组合；NFSP在100英雄分支需动作抽象，损失英雄级信息。
- 条件消融：MAPPO收益依赖value norm/clip与稠密奖励；DRON需稳定可观测对手风格；PSRO依赖收益精度与策略多样性。
- 离线是硬约束：纯NFSP/PSRO/league需要在线self-play；优先 DRON + BC-warmed MAPPO，再有保真模拟器才上保守离线PSRO。
- 既有特征工程负面结果支持从原始序列学表示而非堆手工特征；但100英雄+稀疏日志必须强正则。
- 必须先与频率/Elo基线对比再声称收益；CPU 4c/8t 适配小MLP/RNN与≤20的策略群，勿做AlphaStar级league。
