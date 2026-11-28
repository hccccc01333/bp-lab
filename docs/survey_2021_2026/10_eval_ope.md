# 评测 / OPE / 鲁棒性方法论（2021–2026 + 经典基线）

> 面向 KPL BP：20 手序贯决策、BO3/5/7 全局 BP、~100 英雄、CPU-only 4c/8t 16GB、torch CPU、离线数据。
> 出处均为直接抓取验证的 arXiv 页面（HTTP 200）；`web_search` 因额度不足（402）不可用，未用它。

| 名称 | 年份 | 出处(短) | 核心 | 与BP的映射 | 关键条件 | CPU/数据局限 |
|---|---|---|---|---|---|---|
| IPS / SNIPS / PDIS | 1952 / 2016 | Horvitz-Thompson; [Jiang & Li ICML'16](https://arxiv.org/abs/1511.03722) | 用目标/行为策略倾向比的连乘重加权回报；SNIPS 自归一化、裁剪降方差 | 每手 ban/pick 是一个决策，20 手比率连乘估计候选 BP 在 BO3/5/7 的胜率 | 倾向已知且远离 0；人类教练近乎确定性时权重坍缩、ESS 极小 | O(N×H) CPU；需行为倾向；1e4–1e5 局；本项目 ESS 已崩，不可直接用 |
| Doubly Robust / AIPW | 2016 | [Jiang & Li ICML'16](https://arxiv.org/abs/1511.03722) | 给 IS 加 Q 模型作控制变量；倾向或模型其一正确即无偏；轨迹版 per-decision | 每手 Q(s,a)=剩余 BO 系列胜率期望；DR 残差用日志倾向修正 20 手偏差 | 两个 nuisance 至少对一个；都错或倾向近 0 则失败 | 小 MLP/线性 Q + 倾向模型，CPU 分钟级；须 cross-fit；本地 Q AUC 0.63 不合格 |
| SWITCH-DR | 2017 (arXiv 2016) | [Wang, Agarwal, Dudík ICML'17](https://arxiv.org/abs/1612.01205) | 用数据驱动的开关在 IS 与模型估计间插值；agnostic contextual bandit 下 minimax MSE | 逐手在重加权日志与胜率模型间切换；适合英雄/版本分组模型质量不齐 | 模型部分有用；阈值误设或某些区域模型极差则失效 | 与 DR 同数据；阈值靠内部 MSE 代理；20 步扩展是启发式；CPU 便宜 |
| Fitted Q Evaluation (FQE) | 2019 | [Le, Voloshin, Yue ICML'19](https://arxiv.org/abs/1903.08738) | 迭代做一步 Bellman 回归，用目标策略 Q 初值评估，无需重要性权重 | 对 20 手反向归纳：第 t 手 Q 由 t+1 目标训练；初态=BO 系列起点，值=mean Q | 有覆盖且函数逼近可用；off-support 动作或 20 步 Bellman 误差累积则失败 | N×20 次 Bellman 拟合，小模型 CPU 可行但慢；超参敏感；需留出验证 |
| ECE / Temperature Scaling | 2017 | [Guo et al. ICML'17](https://arxiv.org/abs/1706.04599) | 分箱置信-准确差(ECE)；单标量 T 软化 logits，不改变 argmax | 校准喂给 OPE 权重/模拟器的 pick、win 概率；BO3/5/7 胜率预测须诚实 | 整体过度自信有效；分组型失准需 per-group T；小样本分箱不稳 | 留出 10–20% 校准集，标量 NLL 拟合，CPU 可忽略；本地已证近乎无用 |
| Paired / Stratified Bootstrap CIs | 1979 / 2021 | Efron; [Agarwal et al. NeurIPS'21 (rliable)](https://arxiv.org/abs/2108.13264) | 对配对评估单元重采样得到差值分布；报分层 bootstrap CI、IQM、改进概率 | 新旧 BP 策略在相同局面/BO 系列上配对；CI 判断 20 手改动是否真实 | 单元独立；同场次/对手相关时须按 match 做 block bootstrap | 1e2–1e3 次重采样，CPU 秒–分钟；无需重训模型；小数据 CI 很宽 |
| Group DRO (worst-group) | 2020 (arXiv 2019) | [Sagawa et al. ICLR'20](https://arxiv.org/abs/1911.08731) | 加重高损失组并正则，最小化最差组损失，抑制平均意义上的伪相关 | 组=英雄/版本/选手层级；按最差组目标训练 BP 价值或策略，避免单一 meta 主导胜率 | 组标签已知、验证看最差组；组太小/噪声大或无正则则过拟合离群点 | 需组标注（原始日志没有）；约 2–3x ERM；小网 4c 可行 |
| Reliable OPE (DRO bounds) | 2023 (arXiv 2020) | [Wang, Gao, Zha, OR 2023](https://arxiv.org/abs/2011.04102) | 在经验模型周围建 DRO 不确定集，给出悲观/乐观的非渐近置信界 | 给出 20 手 BP 胜率的下置信界；LCB 超过基线才在 BO3/5/7 分层部署 | 半径由集中不等式选；过长 horizon 使界宽到无用 | 每次评估一个小凸优化，CPU 分钟级；半径校准难；实用增益未证 |
| DR-DRO OPE / Learning | 2022 | [Kallus, Mao, Wang, Zhou ICML'22](https://arxiv.org/abs/2202.09667) | 有效影响函数 + 上下文/奖励偏移的歧义集，DR 与 DRO 结合 | 版本/meta 漂移下评估：日志局做 DR 修正，并对 BO 系列中的冷门英雄组合加 DRO 惩罚 | 有界散度偏移且 nuisance 尚可；无界偏移或倾向/奖励估计差则失败 | 实现重；小数据下半径与 nuisance 不稳；须做条件消融 |
| Model-based counterfactual rollout (MOPO-style) | 2020 | [Yu et al. NeurIPS'20](https://arxiv.org/abs/2005.13239); [repo](https://github.com/tianheyu927/mopo); Dyna (Sutton 1991) | 学动力学/奖励模型，在模拟器中 rollout 目标策略，用不确定性惩罚抑制 off-support | 为未见 BP 策略或 BO3-5-7 格式模拟 20 手对局；惩罚标记未见英雄组合，避免幻觉胜率 | 转移稠密且覆盖好；100 英雄离散组合稀疏或 20 步模型偏差累积则失败 | 小集成 1e4 局，4c 分钟–小时；rollout 便宜；模型偏差可能大于 OPE 方差 |

## recommended_shortlist

1. **Paired / stratified bootstrap CIs (rliable, arXiv:2108.13264)** — 最便宜且普适；先建配对/分块置信区间基础设施，否则任何策略改进结论都不可信。
2. **FQE (Le et al. 2019, arXiv:1903.08738)** — 不需行为倾向，反向归纳天然贴合 20 手 BP；代价是 Bellman 误差累积，须做 held-out 与 horizon 消融。
3. **Cross-fitted DR / AIPW (Jiang & Li 2016, arXiv:1511.03722)** — 仅当日志含可用倾向且 Q 模型显著改善时实施；否则跳过，改用带不确定性惩罚的模拟 rollout 作压力测试。

## family_notes

- 验证说明：`web_search` 因额度不足（402）不可用；全部 arXiv 链接经 WebFetch 直连确认 HTTP 200。
- **本项目 ESS 崩塌证据**：轨迹 IPS `w=∏ p(top1_h)/p(coach_h)`，165 局、平均 8.5–8.8 手：ban ESS **1.30/165 (0.8%)**、pick **1.98/165 (1.2%)**；log 权重范围 [1.3,17.5] / [2.3,17.7]；单局贡献总权重 87.4% / 70.4%（`docs/eval_ope_conclusion.md:46-57`，`reports/ope_trajectory_check.json`）。
- 这是结构性限制而非实现问题：16–20 手连乘 × 165 局 × 弱 outcome 模型。SNIPS 有偏但救不了 ESS；需要 ×10 以上轨迹、per-hand 即时奖励，或准得多的 Q——当前都没有（`docs/eval_ope_conclusion.md:65-70`）。
- **本地 DR 障碍**：draft value model AUC 0.63 且 sigma 无效，不够格当控制变量，DR 会退回有偏 direct method（同文档 :59-63）；因此短名单里 DR 排第三且附带前置条件。
- **本地校准负结果**：temperature scaling ban T=1.10 仅降 NLL 0.0009（CI 跨 0）、pick T=1.00 不动；ECE ban 0.036 / pick 0.076——selector 本来校准尚可，不值得再投入（同文档 :12-13）。
- 评估收益的现实来源是把"点估计胜率"换成配对/分块 bootstrap 的差值区间与最差组/分层报告；这改善尺子，不提升策略本身。
- FQE 绕开倾向估计，但用 Bellman 误差累积换 ESS 崩塌；20 步、~100 英雄的组合状态覆盖是硬约束。此前特征工程负结果更可能反映弱覆盖/弱因果杠杆，而非缺算法。
- DRO 界数学严谨但在 H=20 下过宽；模拟器 rollout 在 100 英雄组合空间易产生幻觉。两者只作压力测试与敏感性分析，不作"超过教练"的正向证据。
