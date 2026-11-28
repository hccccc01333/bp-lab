# 03 单智能体策略优化与深度RL (2021–2026 + 经典基线)

面向 KPL BP：每局 20 步连续决策、BO3/5/7 全局 BP、约 100 英雄、多局不完全信息。CPU 4c/8t 16GB、torch CPU、离线数据。已验证来源（arXiv 直接抓取；web_search 返回 HTTP 402）。

| 名称 | 年份 | 出处(短) | 核心 | 与BP的映射 | 关键条件 | CPU/数据局限 |
|---|---|---|---|---|---|---|
| Masked PPO | 2017 | Schulman, arXiv:1707.06347 | 裁剪代理目标 min(rÂ,clip(r,1±ε))Â；GAE(λ)；K 轮 mini-batch；非法英雄 logit→−∞ 后 softmax 重归一化，old/new log-prob 用同一 mask | 20 步 ban/pick = 一条轨迹；每步屏蔽已用英雄；BO3/5/7 = 至多 7 条共享英雄池的轨迹，终局胜负奖励 | 需逐步 shaping reward、精确 mask、self-play/league；只有终局奖励时跨约 140 步信用分配失效 | on-policy 丢弃离线日志；低吞吐 rollout 下方差大；ε/λ/epochs 敏感；不能修复此前特征工程失败 |
| Rainbow DQN | 2017 | Hessel, AAAI18, arXiv:1710.02298 | Double+dueling+PER+noisy+n-step+分类分布；消融显示 PER、n-step 贡献最大，noisy/分布项边际 | Q(s,hero) 100 头；已用英雄 Q=−1e9；逐步奖励来自 BP 模拟器，每 BO 局一个 episode，γ<1 | 天然适配离散有限动作；replay 被失败/旧版本 draft 主导时失效，需均衡采样 | Atari 增益不自动迁移；PER 放大日志偏差；100 头 dueling Q 便宜但 BO 信用分配弱 |
| QR-DQN | 2017 | Dabney, AAAI18, arXiv:1710.10044 | 用 quantile Huber ρ_τ 学回报 Z(s,a) 的 N 个分位数，无固定支撑；重加权 τ 做风险敏感 | 分位数均值排序选人；下分位/CVaR 在对手不确定下给稳健 pick；分位头同样 mask | 结果随机（对手池、BO 长度）时有效；奖励确定性时退化为带开销的 DQN | Rainbow 六部件之一；小数据增益小；分位交叉未解决；N≤32 时 4c 可承受 |
| SAC / Discrete-SAC | 2018/2019 | Haarnoja arXiv:1801.01290; Christodoulou arXiv:1910.07207 | 最大熵 J=E[Σ(r+αH(π))]；off-policy；离散版 softmax 分类策略 + 自动 α | 未屏蔽英雄上的随机 softmax 探索组合；replay 混合日志与模拟 draft；α 控多样性 | 有 replay + 自动 α 时样本高效；最优 pick 近确定时熵反而拉离最优 | 原始为连续动作，必须换离散推导；α 失调节省不了 rollout；小数据 critic 过拟合 |
| TD3 | 2018 | Fujimoto, ICML18, arXiv:1802.09477 | min(Q1,Q2) 抑制高估；延迟 actor；目标策略平滑噪声；纯连续动作 | 本身非离散：只借用 clipped-double-Q 到 100 英雄集成 critic；离线可用 TD3+BC 式行为克隆 | 作为高估控制有效；原样用于离散 mask 失败，英雄 ID 无平滑意义 | 仅作基线/技术供体，不可直接部署；双 critic 有成本，收益低于 Rainbow/DroQ |
| DroQ | 2021 (ICLR22) | Hiraoka, arXiv:2110.02034 | dropout+LayerNorm 小 ensemble Q + 高 UTD，达到 REDQ 样本效率、SAC 级算力 | 每 draft 高更新次数从稀缺 offline→online 数据榨取更多梯度；ensemble Q 降 100 头偏差 | 需 off-policy replay 与足够更新；小静态日志上高 UTD 过拟合；需离散化改造 | 源于连续控制；高 UTD + 推理 dropout 在 4c 上昂贵（需调小）；集成增益有限 |
| IQL | 2021 | Kostrikov, ICLR22, arXiv:2110.06169 | 上 expectile V(s) 用非对称 L2；Q 用 value backup；actor=exp(β(Q−V)) 加权 BC，从不查询 OOD 动作 | 仅用 KPL 日志训练，不评估未记录组合；mask=日志可得性；AWR 偏向获胜 draft | 日志覆盖强 draft 时有效；τ≈0.7–0.9、β 需扫；缺好组合时被行为支撑上界锁死 | 最便宜离线法（value+Q+BC，无 ensemble），4c 可行；离线无法发明新阵容，需在线微调；继承日志偏差 |
| CQL | 2020 | Kumar, NeurIPS20, arXiv:2006.04779 | min_Q α(E_{a∼μ}Q−E_D Q)+Bellman 误差，压低非数据集动作 Q，给出价值下界 | 惩罚未记录/禁用英雄的 Q，避免 OOD 外推伪造强 draft；须叠加硬 mask | 窄/多峰日志有效，有下界保证；α 过大拒绝新 pick；需离散 CQL 变体 | 额外 OOD Q 项约 2× 前向；过度保守杀掉新版本探索；稀疏胜负标签使信号弱，α 主导结果 |
| IMPALA (V-trace) | 2018 | Espeholt, ICML18, arXiv:1802.01561 | actor/learner 解耦；V-trace 用截断 ρ,c 做离策略校正；面向吞吐与多任务迁移 | 并行 actor 可生成大量 BO draft，V-trace 校正陈旧策略；单机 4c/8t 喂不饱 learner | 需大量 actor 与低延迟传输；单 CPU 盒上预期负结果，不如 masked PPO | 基础设施重型负对照；4 核下复杂度不合理，仅作完整性收录 |
| DreamerV3 | 2023 | Hafner, arXiv:2301.04104 (Nature 2025) | RSSM 世界模型；想象 rollout 训练 actor-critic；symlog + two-hot 均衡回报；单配置跨 150 任务 | 可想象后续 pick；但对手隐藏意图使世界模型本身成为未解难题 | 像素/长时域/多步训练时强；小样本近表格数据失败 | 世界模型+想象在 4c/8t 上过重；无公开 BP 结果，负结果参考，非候选 |

## recommended_shortlist

1. **Masked PPO** — mask 一致 + self-play/league；4c CPU 上最可部署的基线。
2. **IQL** — 从 KPL 日志离线引导再在线微调；最便宜的“正经”日志利用方式。
3. **Discrete SAC** — 带 mask 的离策略样本效率；实现简单、复用全部 draft 数据。

## family_notes

- 结构错配：BP 是对战略对手的 20 步排列博弈，单智能体 RL 把对手折叠进环境 ⇒ 非平稳，无收敛保证。
- 只给终局胜负奖励，跨约 20 步×BO3-5-7 的信用分配方差极大；需逐步 shaping 或 league。
- 离线侧只有 IQL/CQL 是正经用日志的方法，但都被行为支撑约束：继承获胜 draft 偏差，不会发现新阵容。
- mask 必须在策略、log-prob 重算、Q target、离线过滤四处完全一致；泄漏 ⇒ 非法 pick。
- 消融纪律：定种子做 full-vs-no-mask、no-PER/no-n-step、clip-off、τ/β/α 扫描；报相对行为克隆基线的胜率与 bootstrap CI，而非奖励曲线。
- CPU 现实：4c/8t/16GB torch CPU ⇒ 小 MLP、N≤32 分位、ensemble/UTD 只能适度；IMPALA、DreamerV3 是负结果对照。
- 此前特征工程为负 ⇒ 表征不是瓶颈；先验证端到端 RL 确实强于强行为克隆基线，再信任上述方法。
- 来源经 arXiv 直接抓取验证；web_search 因 HTTP 402 不可用。
