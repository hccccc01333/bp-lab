# 规划与搜索 MCTS/AlphaZero系（2021–2026 + 经典基线）

| 名称 | 年份 | 出处(短) | 核心 | 与BP的映射 | 关键条件 | CPU/数据局限 |
|---|---|---|---|---|---|---|
| UCT-MCTS（经典基线） | 2006 | Kocsis&Szepesvári, ECML, doi:10.1007/11871842_29 | UCB1选点，随机rollout估叶值，取访问最多动作；有限完美信息MDP一致 | 节点=20个BP槽；rollout采样合法英雄/对手回应；编码ban规则与BO3/5/7跨局ban | 模拟器廉价、horizon≈20、rollout与结果相关时有效；约100分支且无对手模型则失效 | 4c轻松；仅需日志轻量rollout统计；隐藏信息下策略融合，IIG中UCT可随时间退化(Lisy14)；仅作对照 |
| PIMC/Determinization（含+Postponing） | 2001/2012/2024 | Ginsberg, GIB, JAIR 14, doi:10.1613/jair.820；Arjonilla24, arXiv:2408.02380 | 从信息集采样隐藏态→按完美信息求解→动作投票；快但有策略融合/非局部性 | 采样对手未公开英雄池/意图阵容，每个样本解20槽BP再投票；BO每局重采样 | 隐藏信息与己方动作近似独立且先验校准时好；对手随己方选择自适应则失败 | 极便宜，适配4c；需校准隐藏态先验；2024 postponing仅缓解不根治；须与IS-MCTS等sim对比 |
| IS-MCTS | 2012 | Cowling et al., TCIAIG 4(2), doi:10.1109/TCIAIG.2012.2200894 | 节点=信息集；每次访问带一个先验采样隐藏态；对信息集动作做UCT | 节点=公开BP前缀；每次访问采样对手池/阵容，用日志对手策略rollout剩余槽；一棵树跨BO局 | 信息集小、采样器贴近真实对手时可用；无一般Nash收敛保证，对先验误设敏感 | 1k–10k sims/步仅在小网络下可行；神经版昂贵(MAPLE26)；UCT选择在IIG可劣化到劣于Nash(Lisy14)，宜换Exp3/后悔匹配 |
| AlphaZero（含AlphaGo Zero） | 2017/18 | Silver et al., arXiv:1712.01815；AGZ, Nature 2017 | PUCT由(p,v)网引导；自博弈产出(状态,搜索策略,结局)目标并蒸馏 | 状态=20槽BP盘+BO上下文；策略头约100英雄，价值头预测系列赛胜负；全局BP为多局观测 | 需完美信息模拟器、海量自博弈、规则平稳；4c+约100分支严重欠训练 | 超算24h级算力；离线日志替代自博弈会分布偏移；忽略隐藏信息；先验特征已失败⇒先离线初始化(p,v) |
| Expert Iteration (ExIt) | 2017 | Anthony et al., arXiv:1705.08439 | MCTS专家改进策略→NN学徒蒸馏→网络再引导搜索；规划与泛化解耦 | 用日志BP状态；简单rollout的MCTS生成更优pick/ban目标；小torch网络蒸馏，复用BO1/3/5/7 | 专家需强于学徒，rollout质量关键；部署状态须接近语料，否则蒸馏放大偏差 | 比AlphaZero低；固定离线语料无需自博弈；MCTS标注仍主导CPU；Hex单一证据，后期版本效应量下降 |
| MuZero | 2019/20 | Schrittwieser et al., arXiv:1911.08265；Nature 2020 | 学隐动力学(h,g,f)预测reward/policy/value，隐空间MCTS，无需规则 | 隐态压缩BP历史含对手倾向；学转移搜pick/ban未来；价值预测BO系列赛结果 | 规则未知/复杂且数据算力充足时强；小数据/随机IIG下MuZero损失可累计误差(Jiang24) | 57 Atari、TPU级训练；4c不可行；已知BP规则时AlphaZero更省，仅模拟器缺失才用 |
| MuZero Unplugged / Reanalyse | 2021 | Schrittwieser et al., arXiv:2104.06294 | Reanalyse用当前模型重搜旧状态生成改进目标；纯离线日志即可训练 | 重搜历史KPL草稿，逐BP状态生成更优目标；离线训练后部署BO3/5/7 | 数据覆盖广、模型可靠时有效；覆盖窄/随机/模型差/算力低即失败(Liu23) | 离线但Reanalyse按每态sim乘算力；需Atari级日志规模；ROSMO以5.6%时间、+43%优于它⇒仅作上界 |
| EfficientZero | 2021 | Ye et al., NeurIPS21, arXiv:2111.00210；YeWR/EfficientZero | MuZero+隐动力学自监督一致性+价值前缀预测；Atari 100k达人类水平 | 低数据体制：从有限草稿学紧凑BP转移；一致性正则化约100英雄的稀疏覆盖 | 视觉/高维输入且交互稀缺时有效；需模拟器；对紧凑BP状态特征的收益未证实 | 论文称比DQN 200M少500倍数据；PyTorch代码但训练假定加速器；4c慢，先迁到紧凑BP态并消融一致性 |
| Gumbel MCTS / Gumbel AlphaZero | 2021/22 | Danihelka et al., ICLR22, openreview.net/forum?id=bERaNdoegnO（DeepMind mctx README佐证） | 节点Gumbel扰动+sequential halving，少sim选动作；Q准确时有策略改进保证 | 20步中每步用8–32 sims对top-k英雄排序，无需遍历约100个动作；每个BO局重算 | 需Q准确、先验支撑全；先验失校准则保证失效；MiniZero中低预算棋盘博弈表现好 | 默认mctx是JAX非torch，需torch移植；halving对价值误差敏感；须在留出草稿上验证再信保证 |
| MAPLE | 2026 | Li et al., IEEE CoG26, arXiv:2605.24139 | 一棵树聚合多个采样隐态的(p,v)，Siamese选信息态；兼顾PIMC与IS-MCTS且成本可控 | 每BP节点跨多个对手隐阵容评估候选英雄；适配BO3/5/7隐态变化 | 需可采样隐态、训练过的选择器与离线对手池标签；仅两个游戏证据 | 单态AlphaZero的小倍数成本；Phantom Go/Dark Hex +291/+136 Elo；无MOBA验证，4c可能超预算，属延伸目标 |

## recommended_shortlist

1. **PIMC/Determinization**：先做近零成本对照，在20步BP上量化策略融合，再决定是否投入NN/CPU预算。
2. **Gumbel MCTS / Gumbel AlphaZero**：唯一在4c、8–32 sims下可信的搜索方案；小torch策略/价值网 + 离线监督初始化，并在留出草稿上验证改进。
3. **MuZero Unplugged/Reanalyse**：仅当日志草稿覆盖广且模型可靠时尝试；否则退到ROSMO正则化一步离线优化（arXiv:2210.05980），其时间仅5.6%而得分+43%。

## family_notes

- 核实说明：web_search因计费(HTTP 402)不可用；上述出处均由web_fetch直查arXiv/Crossref/DOI。Gumbel论文OpenReview直查遇机器人校验，链接由DeepMind mctx README佐证。
- 负面结果1：Liu et al., ICLR2023 (arXiv:2210.05980)——MuZero Unplugged的完整MCTS在数据覆盖窄、随机环境、模型参数不当、低算力下失效；ROSMO用正则化一步替代，时间5.6%、得分+43%，直接警告4c/离线BP场景。
- 负面结果2：Lisy 2014 (doi:10.14311/ap.2014.54.0333)——IS-MCTS内UCT初期逼近Nash，随后随搜索时间退化至劣于Nash；Exp3/后悔匹配选择更优。
- 负面结果3：Jiang 2024 (arXiv:2404.09946)——MuZero损失在随机环境有反例，确定性环境下样本复杂度呈指数级。
- 必做条件消融：同rollout/同sim下 UCT vs PIMC vs IS-MCTS vs MAPLE；sim=8/32/128；离线(p,v)初始化 vs 从头训练；日志隐藏态先验 vs 均匀；一步 vs 全MCTS等墙钟；determinization ± postponing。
- 工程起点：LightZero (arXiv:2310.08348) 面向复杂动作空间与随机性且偏PyTorch；MiniZero (arXiv:2310.11305) 显示算法选择依游戏而异并提出progressive simulation；在torch-CPU上二者优于JAX mctx作为代码基线。
- 结论：无已发表的MOBA BP证据；PIMC/IS-MCTS是廉价诊断，Gumbel是唯一可信低预算搜索，MuZero级自博弈不被本机算力/数据预算支撑。
