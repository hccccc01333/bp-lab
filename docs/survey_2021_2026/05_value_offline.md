# 价值估计与离线强化学习（Value Estimation & Offline RL）

面向 KPL BP：20 次连续禁用/选择决策、BO3/5/7 全局 BP、约 100 英雄、离线日志、不完美信息。目标是从日志中估计胜率与手牌价值，并给出不确定性/校准。10 项算法（含老经典基线）。

| 名称 | 年份 | 出处(短) | 核心 | 与BP的映射 | 关键条件 | CPU/数据局限 |
|---|---|---|---|---|---|---|
| DQN | 2013 | Mnih et al., *Playing Atari with Deep RL*, [arXiv:1312.5602](https://arxiv.org/abs/1312.5602) | Q(s,a) 用 TD target + replay + target net；对英雄贪心取最大预期胜率回报 | 20 个 ban/pick 槽位上约 100 英雄的离散 Q；终局胜负奖励；BO3-5-7 作为 state 中的局数特征 | 需稠密 shaping 或大量多样日志；分布偏移、窄支持、仅终局标签下失效 | 小 MLP，CPU 分钟-小时；20 步稀疏奖励方差大；无 OOD 保护，Q 幅度不能当概率 |
| Bootstrapped DQN | 2016 | Osband et al., *Deep Exploration via Bootstrapped DQN*, [arXiv:1602.04621](https://arxiv.org/abs/1602.04621) | K 个随机 Q head + bootstrap 采样；head 间方差≈认知不确定性；时序延展探索 | 每个槽位每英雄给出胜率区间；head 分歧标记罕见英雄组合与 BO7 版本/meta 漂移 | 需 head 保持多样；共享 trunk 过大会塌缩；日志太小则重采样无效 | K=5-10，约 5-10×DQN，仍 CPU 小时级；集成常欠分散，须在留出集做温度/isotonic 校准 |
| BCQ | 2018 (ICML'19) | Fujimoto et al., *Off-Policy Deep RL without Exploration*, [arXiv:1812.02900](https://arxiv.org/abs/1812.02900) | VAE 学行为动作分布；actor 做 perturb-and-clip 贴合数据支持；clipped double Q 抑制外推 | VAE 建模日志中各槽位的英雄选择；把候选限制在见过的组合内，在支持内排序 20 步 | 日志中需含强 draft；最优组合缺失或 VAE 在稀疏组合上塌缩则失败 | VAE+actor+双 critic，CPU 小时级；连续控制血统，离散 token 化别扭；支持约束会锁死弱 meta |
| CQL | 2020 (NeurIPS'20) | Kumar et al., *Conservative Q-Learning*, [arXiv:2006.04779](https://arxiv.org/abs/2006.04779) | OOD 动作压低 Q、数据动作抬高 Q；理论上给出策略价值的下界；有离散版本 | 保守 Q(s,hero) 给出每槽位胜率下界，惩罚从未被选的英雄；BO 长度进 state | 需足够覆盖与合适 alpha；alpha 过大或数据过窄会过度保守、欠拟合 | 每次更新多一个 OOD 惩罚项，CPU 友好；alpha 须用留出 OPE 调；稀疏 20 步奖励放大偏差，CPU grid 昂贵 |
| AWAC | 2020 | Nair et al., *AWAC*, [arXiv:2006.09359](https://arxiv.org/abs/2006.09359) | 策略更新=加权 MLE，权重 exp(优势/λ)；把策略改进写成优势加权行为克隆 | 每槽位按“胜率优势”重加权日志英雄选择，20 次加权 BC；λ 控制保守度 | 优势估计需可靠；终局奖励稀疏导致优势噪声大、λ 设置不当则失效 | 单 critic + 加权 BC，CPU 便宜；为 offline→online 微调设计，纯离线增益有限；exp 权重高方差 |
| IQL | 2021 (ICLR'22) | Kostrikov et al., *Offline RL with Implicit Q-Learning*, [arXiv:2110.06169](https://arxiv.org/abs/2110.06169) | 对数据动作的价值取上分位数（expectile），从不查询 OOD 动作；策略=优势加权 BC | expectile τ 选出每槽位最优已观测英雄，AWR 克隆；BO3-5-7 编码进 state，数值稳定 | 窄日志 + 稀疏奖励可用；最优英雄未出现或 τ 极端时退化 | V+Q+actor，CPU 分钟-小时，超参少；小数据默认首选；无下界，值非校准概率，τ/β 敏感 |
| TD3+BC | 2021 (NeurIPS'21) | Fujimoto & Gu, *A Minimalist Approach to Offline RL*, [arXiv:2106.06860](https://arxiv.org/abs/2106.06860) | TD3 actor loss 加 λ·BC 项与状态归一化；最小改动，运行时间约减半 | 英雄选择被拉向日志中的 pick；clipped double-Q 排序候选；历史覆盖 20 步 | 近专家日志效果好；数据次优时 BC 项主导；终局奖励信号弱则梯度不足 | 双 critic+actor，CPU 上最便宜的严肃基线；连续控制血统需离散化适配；λ 敏感，继承 TD3 低估偏差 |
| Decision Transformer | 2021 (NeurIPS'21) | Chen et al., *Decision Transformer*, [arXiv:2106.01345](https://arxiv.org/abs/2106.01345) | 因果 Transformer 建模 (return-to-go, s, a) token；按目标回报条件生成动作，无 Bellman 备份 | 20 槽位与英雄 ID + return-to-go 做 token；以目标胜率条件生成；局数 token 区分 BO3/5/7 | 需长且多样、回报较高的轨迹与较稠密奖励；仅终局胜负标签时 RTG 无信息 | 小 GPT，T≈60-100，O(T²)，CPU 小时/epoch；RTG 非校准概率，目标回报选择主导，窄日志下可能输给 BC |
| Trajectory Transformer | 2021 (NeurIPS'21) | Janner et al., *Offline RL as One Big Sequence Modeling Problem*, [arXiv:2106.02039](https://arxiv.org/abs/2106.02039) | 状态/动作/奖励离散成 token；GPT 建模整条轨迹；回报条件前缀 + beam search 规划 | 离散英雄 token 天然对齐 20 槽位；beam search 搜合法 draft 序列；回报 token 编码 BO 目标 | 需大轨迹语料与良好离散化；小数据或搜索预算不足时失败 | GPT + beam search 在 CPU 上很重（小时-天），16GB 内存够但时间瓶颈；无 critic，胜率仅来自条件 token，未校准 |
| Diffuser | 2022 (ICML'22) | Janner et al., *Planning with Diffusion for Flexible Behavior Synthesis*, [arXiv:2205.09991](https://arxiv.org/abs/2205.09991) | 对整条轨迹做去噪扩散；梯度引导采样走向高回报；inpainting 施加约束 | 去噪生成 20 步英雄序列，合法性用 inpainting；胜率引导；BO 上下文做条件 | 需稠密奖励与长视野；小日志、类别型动作、紧 CPU 预算下失败 | U-Net + 多步去噪 + 引导，CPU 每次规划秒-分钟级；连续动作血统需重设计离散英雄 token，最低优先级 |

## recommended_shortlist
1. **IQL（离散版）**——小数据、稀疏奖励下最稳且便宜的默认方案；不查询 OOD 动作，同时产出 V/Q 与策略。
2. **CQL（离散版）**——直接给出保守/下界的胜率价值估计，正面解决离线 Q 高估；必须用留出 OPE 仔细调 alpha。
3. **TD3+BC**——最简最快的可运行基线，用来检验在既有特征工程为负结果的前提下，价值类方法相对 BC 是否真有增益。

## family_notes
- 核验说明：上述 arXiv 编号与年份均经直接抓取验证；`web_search` 因供应商 HTTP 402 不可用，故本表是聚焦且可溯源的短名单，非 2021-2026 全量穷尽。补充可见 UWAC（[arXiv:2105.08140](https://arxiv.org/abs/2105.08140)）作为廉价的不确定性加权变体，FQE 作为无需新对局的候选策略 OPE。
- 怀疑性判断：BP 是离散动作（约 100 英雄）、20 个顺序槽位、对手 pick 在揭示前不可见、终局胜负奖励稀疏，且日志来自强行为策略；车队、版本、蓝红方、选手、赛事都是强混杂。
- 若人工特征已得负结果，边际信号可能本就很小：多数方法只会重学“这些英雄会赢”，而非选择的因果价值。必须设 BC/胜率 logit 对照、按赛事与时间的留出切分（禁止同族 draft 随机切分）、并把版本/方/队/比分显式入模。
- 数学与负结果：CQL 下界依赖覆盖与正确 alpha，是悲观值而非概率；IQL 的 τ→1 逼近数据内最大值，窄日志会退化；AWAC/IQL 的 exp(A/β) 在小 β 时爆炸；BCQ/TD3+BC 的 clipped double Q 系统性低估。
- 这些 Q 值都不是校准概率：胜率应由单独的留出校准头输出（Brier/ECE、isotonic 或 temperature），并用 bootstrap/jackknife 给区间。
- 值得做的条件消融：仅终局奖励 vs 每局密集标签（BO3/5/7 有 3-7 个中间胜负）；支持内候选掩码 vs 全英雄；20 步历史 vs 当前槽位；alpha/τ/β 扫描；全量日志 vs 仅顶级队子集。
- 算力：4c/8t 偏向小 MLP 与离散版 CQL/IQL/TD3+BC，`torch.set_num_threads(4-8)`、批量推理；DT/TT/Diffuser 是 CPU 时间陷阱。
- 序列模型在低于约 1e4-1e5 条 draft 时主要靠记忆，应先让廉价方法被击败后再上；否则易重复已有特征工程的负结果。
