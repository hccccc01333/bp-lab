# 电竞BP领域系统与竞品（2021–2026 + 经典基线）

| 名称 | 年份 | 出处(短) | 核心 | 与BP的映射 | 关键条件 | CPU/数据局限 |
|---|---|---|---|---|---|---|
| JueWuDraft | 2020/21 | IEEE ToG `10.1109/TG.2021.3095264`; arXiv:2012.10171 | PUCT MCTS + 策略/价值网；监督式阵容胜率 φ 替代随机 rollout；r=Σ_d φ 为 BO-N 做长期价值传播 | HOK/KPL 每局10选(1-2-2-1-1-2-2-1-1-2)，BO3/5/7、先后手轮换、跨局不可复用；**未含 ban**，仅覆盖20步的一半 | 需校准 φ 与足够 MCTS 预算；BO3/5 增益最大；patch 漂移或 ban 主导时失效 | 腾讯分布式 CPU 采样+GPU 训练；102英雄≈5.4e15阵容；4c/8t 须降规模、限模拟数；评估用同一 φ 自打分=循环论证 |
| OpenAI Five Minimax | 2019 | arXiv:1912.06680；draft 见 arXiv:2012.10171 §II | 极小极大 + αβ 剪枝，最坏对手应对，零和完全信息假设 | Dota2 仅17英雄(490万组合)、BO3 表演赛；无 ban/全局BP；100英雄20层树不可行 | 极小池精确基线尚可；大池、隐藏意图、随机对手即失效 | 对局策略150M参数/770 PFlop/s-days/千GPU，draft 搜索本身小；CPU 仅 ≤20英雄 |
| AlphaStar league 自博弈 | 2019 | Nature 575:350, `10.1038/s41586-019-1724-z` | 联盟式种群(main/exploiter)自博弈 + 回放监督热启 + 自回归动作 + 隐状态处理不完全信息 | SC2 无 BP；仅可借鉴对手联赛课程与集合/序列动作参数化，**不是** 20步规划器 | 需廉价稳定模拟器；无模拟器或无对手池即失效 | 数周 TPU、数十 agent；4c CPU 不可复现；常被误引为“draft 方法” |
| Oracle-guided draft search (Dota2) | 2026 | AIIDE `10.1609/aiide.v22i1.43563` | 先训阵容胜率 oracle，再用 MCTS / 协同进化 / Transformer 逐步 ban/pick，交叉对比并集成 | 最接近20步交替 ban+pick 的公开工作；未做 BO-N | 结论相对同一 oracle；oracle 偏差=全盘偏差 | 需标注 draft 数据；搜索 CPU 轻，Transformer 较重 |
| ISMCTS | 2012 | `10.1109/TCIAIG.2012.2200894` | 节点=信息集；每次 playout 按观测确定化隐藏信息再 MCTS，缓解策略融合 | 把对手未揭示选人与全局BP可用性当隐藏集；适配20步交替树 | 隐藏集小且确定化与对手策略一致时有效 | 每步数百~千次确定化；需合法采样器+快速打分；无 KPL 基准 |
| CFR / Deep CFR | 2007 / 2019 | `10.7939/r3q23r282`; arXiv:1811.00164 | 最小化反事实遗憾，平均策略在二人零和下收敛 Nash；Deep CFR 用网络+外部采样近似 | 理论适配隐藏选人；信息集~N^k 爆炸，须按英雄角色抽象 | 小动作空间 + 可验证抽象；离线静态数据难更新 | 全树遍历/百万级对局；16GB 下100英雄不可行；BP 论文几乎不报 exploitability |
| 监督胜率模型 (LR/MLP/orderless+attention) | 2016–2023 | 2016 thesis `trap.ncirl.ie/2523/1/weiqiwang.pdf`; 2017 `10.1007/978-3-319-52920-2_3`; 2023 `10.53106/160792642023032402019` | 10人阵容→P(win)：成对特征+LR、MLP、置换不变集合编码+注意力 | 充当 JueWuDraft 与2026 Dota 工作的 φ；orderless 天然匹配5v5 集合 | 标签多、meta 稳定；2023 报 +7%，注意力再 +1.6% | 2016：仅 draft 特征 69.8%；加特征与 MLP 无显著提升（负面结果）；准确率≠决策质量，须校准 |
| BPCoach | 2024 | `10.1145/3637303` | 可视化分析系统：推荐 + 胜率预测 + 对比视图，融入队伍熟悉度/风格/patch | ~100英雄 BO-N 职业 BP、跨局禁用；教练决策支持而非自主策略 | 需可解释性与 patch 上下文时有价值 | 定性评估（案例/用户研究）；非可 head-to-head 基准算法 |
| DraftComPromise | 2024 | `10.1109/GEM61861.2024.10585636` | 统计 champion 影响→实时推荐；与4个 LoL 工具对比 | LoL 单次10选(150+英雄)；无 BO-N/全局BP | 仅适合作为行业 UX 基线，实际策略无效 | 强负面结果：所有工具均未统计显著超过50%胜率；无序列规划与对手适配 |
| Patch-routed MoE | 2026 preprint | `10.21203/rs.3.rs-10581875/v1` | 共享主干 + 按 patch ID 路由的专属专家，隔离适应、声称零遗忘 | 解决 KPL 版本/meta 漂移；是重校准层，非规划器 | patch ID 已知且按 patch 到数据；短流或 patch 内漂移失效 | 约半数样本达微调平台；63% 独立模型存储；未评审、无 KPL 验证与决策质量指标 |

## recommended_shortlist（优先实现前3）
1. **JueWuDraft-lite**：离线校准胜率 φ + PUCT MCTS + Σφ 长期 BO-N 回报；把 ban 步与可用性 mask 显式加入状态；每步限 10²–10³ 次模拟以适配 4c CPU。
2. **Orderless 阵容胜率模型**：置换不变集合编码 + 严格按时序/patch 切分与校准（Brier/ECE）；保留 LR / Bradley-Terry 硬基线——鉴于既往特征工程负面结果。
3. **ISMCTS 确定化 + patch 重校准**：对隐藏对手选人与全局BP可用性做确定化；在留出 patch 上做 head-to-head，禁止用同一 φ 自评分。

## family_notes
- 形式化：20步交替 ban/pick，状态 s∈{0..N,∅}^20 + legality mask，D∈{3,5,7} 局，全局BP跨局移除英雄；所有实用方法都分解为「学 φ + 在树上搜/决策」。
- JueWuDraft 的 r=Σ_d φ、PUCT `a_t=argmax_a[Q+c_puct·U−VL/C]` 是最清晰的可部署数学形式；其 φ 为监督学习而非 RL。
- 把隐藏意图当完全信息是 PIMC 近似：策略融合与非局部性正是 ISMCTS/CFR 要修的问题，但两者在 KPL 上均未验证。
- 负面结果优先：2016 Dota 仅 draft 特征 69.8%，加特征+MLP 无显著提升；2024 LoL 所有工具均未超过50%胜率——与本项目特征工程失败一致。
- 评估缺陷：多数论文用与搜索同一个 φ 模拟打分=循环论证；缺留出 patch、真实职业决策、exploitability；无公开 KPL 基准。
- 未解决：完整20步 ban+pick 建模（JueWuDraft 只做10选）、BO3/5/7 全局BP 数据集与标准基线、patch 漂移下 φ 的在线校准、对手意图建模与非完全信息严格性。
- 算力：C(100,10)≈1.7e13，full minimax 与表格 CFR 不可行；PPO (arXiv:1707.06347)、DQN (arXiv:1312.5602；小样本 closed drafting arXiv:2310.20654) 只是廉价 RL 基线，OpenAI Five/AlphaStar 量级不可部署。
- 落地：每个 patch 预计算 φ，每步强制可用性 mask，预算 ≈20×D 次推理，patch 更新后必须先重校 φ 再信任搜索输出。
