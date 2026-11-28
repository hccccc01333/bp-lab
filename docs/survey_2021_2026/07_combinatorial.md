# 组合优化 / 运筹 / 组合bandit — KPL BP 算法 survey

场景：每局 20 手 ban/pick，BO3/5/7 全局 BP（同一英雄全系列仅一次），~100 英雄，离线数据，CPU 4c/8t 16GB，torch CPU，前期特征工程为负结果。以下 10 项为最相关算法（含仍在用的老基线）。出处已用 web_fetch 核验 arXiv 记录；web_search 因 HTTP 402（余额不足）不可用。

| 名称 | 年份 | 出处(短) | 核心 | 与BP的映射 | 关键条件 | CPU/数据局限 |
|---|---|---|---|---|---|---|
| 0-1 MILP / B&B | 1958 | Gomory, *Solving LPP by Integer Methods*（无已验证 URL） | 每 hero/game/slot 一个 0-1 变量，最大化线性价值和，约束含每系列每英雄最多一次、角色、20 手；LP 松弛分支定界 | 全局 BP = x(h,g) ≤ 1；每局给定对手状态求 ban/pick 方案，枚举 top-K 作为 20 手序列候选，BO3/5/7 为耦合子问题 | 价值近可加且约束主导时有效；价值模型有偏时给出自信的错误答案；不建模对手 | ~14k 二进制变量，HiGHS/CBC 4 核秒级；需离线日志估 hero/game 系数。最坏 NP-hard；输入垃圾则输出垃圾 |
| CP-SAT (OR-Tools) | 2023（工具 2016+） | Perron/Didier/Gay CPAIOR 2023；https://developers.google.com/optimization/cp/cp_solver | CDCL/SAT + CP 传播，整数/bool 变量，AllDifferent、reified、线性约束与界限传播优化 | 直接编码全局 BP：全系列每英雄最多一次、每局 5 pick、角色配额、ban 排除、反制蕴含；BO7 联合求解，每手后增量重解 | 约束是瓶颈时最佳；不是学习方法，无法发现模型里没有的协同 | 纯 CPU；~700 bool + 线性约束；整数系数需缩放；pairwise 协同项多会超时；无不确定性处理 |
| Hungarian / 线性指派 | 1955 / 1957 | Kuhn, NRLQ 2 (1955); Munkres, SIAM J. Appl. Math 5 (1957) | O(n³) 最大权二部匹配，对偶势给出最优证书 | ban 后把 5 英雄分配到 5 角色位；已用英雄从费用矩阵删除以体现全局 BP | 角色独立近线性时的 sanity baseline；协同/反制与对手自适应下失效 | 100×5 矩阵 <1ms；只需标量 hero-role 亲和。严格线性、无组合项、忽略 20 手序列 |
| 0-1 / 多重选择背包 DP | 1957 | Dantzig, *Discrete Programming*（无已验证 URL） | dp[c] 伪多项式容量递推；多重选择版强制每角色一位英雄 | 每局 = 5 槽背包；系列 = 共享英雄预算的多背包（全局 BP）；ban 阶段移除使对手价值最大化的英雄 | 加性价值成立时快速可解释；有协同/反制即失败 | 容量 ≤5，100 英雄，微秒级；加性独立假设很可能不成立，风险在模型而非算力 |
| Submodular 贪心 + lazy | 1978 | Nemhauser/Wolsey/Fisher, Math. Programming 14 (1978); Minoux lazy greedy 1978 | 单调次模 + 基数/拟阵约束下贪心达 1−1/e；lazy 减少 oracle 调用 | 组合价值 = 协同/反制覆盖；每手取最大边际增益英雄，受 5 槽与全局 BP 可用集约束 | 仅当 f 真单调次模时成立；多样性/覆盖比精确交互更重要时好用 | 只需子集价值 oracle，~100×5 次边际评估/手；协同常是超模（互补）使保证失效；小数据边际噪声大、贪心顺序敏感，先做次模性检验 |
| CMAB / 组合半 bandit UCB | 2010 / 2013 | Gai/Krishnamachari/Jain arXiv:1011.4748; Chen/Wang/Yuan arXiv:1407.8339 (ICML 2013) | 每轮选子集、观察每臂奖励，逐臂 UCB + 离线优化 oracle → 亚线性 regret | 臂=英雄；动作=5 人阵容+ban；反馈=逐英雄贡献（若有）；全局 BP=用后删臂；BO3/5/7 仅 3–7 轮 | 平稳奖励、重复轮次、半 bandit 反馈才成立；自适应对手与仅胜负反馈下失败 | 离线日志可初始化均值；需逐英雄归因（常规胜负日志没有）。T≤7 远低于渐近区，近似纯利用先验；补丁/版本导致非平稳 |
| 一般奖励 CMAB（非线性） | 2016 | Chen/Hu/Li/Li/Liu/Lu arXiv:1610.06603 (NIPS 2016) | 奖励为所选臂的 Lipschitz 函数，用 (α,β)-近似离线 oracle + UCB 扰动，有界 regret | 允许组合价值非线性（协同/反制）而非加性；动作=draft slate，oracle=上面 CP-SAT/MILP | 协同可写成平滑 f 且有高效离线优化器时适用；离散查表交互失效 | 需平滑常数与多次 oracle 调用，100 英雄 CPU 可行；小数据无法验证 Lipschitz 假设，oracle 误差累积 |
| Bandits with Knapsacks (BwK) | 2013 | Badanidiyuru/Kleinberg/Slivkins arXiv:1305.2545 (FOCS 2013) | 每臂得奖励并消耗预算；乘性权重对偶价格，选价格调整后最大奖励臂；O(√T) regret | 预算=全局 BP 下未用英雄与剩余局数；每次 pick 消耗英雄；奖励=估计局胜率。直接决定强英雄留到哪局 | 硬资源约束下跨局英雄池分配的最贴切模型，需多系列重复与可观测奖励 | 更新仅几次乘法，CPU 极轻；单 BO7 仅 3–7 步几乎不学习；对手自适应；失败的特征工程使价值模型成瓶颈 |
| Adversarial BwK / both-worlds | 2019 / 2022 | Immorlica 等 arXiv:1811.11881 (FOCS 2019, JACM 2022); Rangi 等 arXiv:1811.12253 | 对抗奖励/成本 + 预算，primal-dual 或 best-of-both-worlds，无随机性假设 | 把对手 BP 与版本 meta 视为对抗；为 BO7 分配英雄池，保证对强反制对手的最坏系列价值 | 对手自适应/分布漂移时求稳健而非峰值性能 | CPU 轻；需每局奖励/成本反馈。最坏情况保证牺牲利用；少局数下方差高，可能囤积英雄 |
| Offline learning for CMAB | 2025 | Liu/Dai/Zuo/Wang/Joe-Wong/Lui/Li arXiv:2501.19300 (2025) | 固定日志数据在有限覆盖下学组合动作价值，离线 oracle + 方差感知估计 | 正对 KPL 离线日志：从历史 draft 学英雄集合价值，无需线上探索，输出喂给 CP-SAT/BwK | 日志策略覆盖了将选动作时有效；未见组合无反事实识别即失败 | 需日志 draft 与 propensity、英雄子集覆盖；CPU 可行、无线上采样。职业队 meta 窄，覆盖假设很可能破裂；外推偏差；方法新、复现少 |

## recommended_shortlist

1. **CP-SAT（第 2 行）**：精确编码全局 BP 与 20 手约束，每手增量重解。便宜、可审计、最强可部署基线。
2. **Bandits with Knapsacks（第 8 行）**：唯一目标本身就是「BO7 跨局英雄池分配」的方法；CPU 极轻、有理论、可用离线数据初始化。
3. **Submodular 贪心 + lazy（第 5 行）**：便宜且在次模性成立时有 1−1/e 保证；先做次模性检验，再作为组合价值基线。

## family_notes

- 核心怀疑：这些方法都只优化给定的价值模型，救不了已经为负的特征工程；必须把「价值模型」与「优化器」分开做条件消融。
- 先验证再信保证：次模性、奖励平稳性、日志动作覆盖三者任一不成立，相应理论保证即失效。
- T = 3–7 局远小于 bandit 渐近区间，regret 界基本只是装饰；稳健的小样本先验比在线学习更重要。
- 组合项的来源（协同/反制）本身不稳定：版本、补丁、对手池变化会让离线估计快速过期。
- 反制对手是自适应而非 i.i.d.，把其当成随机臂会系统性高估己方阵容；Adversarial BwK 是安全阀但过于保守。
- 可加性（MILP/背包/Hungarian）与超模协同矛盾；次模覆盖与真实互补矛盾——两者都需实测，不可默认。
- 出处核验：web_search 返回 HTTP 402（余额不足），改用 web_fetch 直接核验 arXiv 记录与 OR-Tools 文档；未核验的 URL 未写入。
- 备选未入前 10：组合半 bandit 的 Thompson Sampling（arXiv:1803.04623）与线性上下文 BwK（arXiv:1507.06738），若重启特征工程可作便宜基线。
- 部署顺序：CP-SAT 生成可行/最优阵容 → BwK 决定跨局英雄保留 → 次模贪心做快速候选筛选；对抗 BwK 仅作下界对照。
