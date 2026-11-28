# 06 — 模仿学习 / 序列模型 / listwise 排序 (2021–2026 + 经典基线)

面向 KPL BP：每局 20 次顺序决策、BO3/5/7 全局 BP、~100 英雄、多局不完全信息博弈。CPU-only 4c/8t 16GB、torch CPU、离线数据。手工特征已负结果，故关注"超越特征"的表示学习/序列建模/生成式方法。

| 名称 | 年份 | 出处(短) | 核心 | 与BP的映射 | 关键条件 | CPU/数据局限 |
|---|---|---|---|---|---|---|
| Action-Masked BC (MBC/经典BC) | 1989起; 2019+游戏AI形态 | Pomerleau ALVINN NIPS 1989; 掩码为 OpenAI Five 等标准技巧(无单一论文) | 专家下一选的监督CE，softmax 仅在合法英雄上归一化；20步自回归模仿，无奖励无搜索 | 每个槽位输出 p(英雄\|前缀)，非法(禁/选)置零；逐局回放专家 draft；BO 系列比分作条件 token | 专家近似确定、状态覆盖密集时有效；稀有态/对手反事实 pick 下协变量偏移、误差级联 | CPU 极轻；1e4–1e5 局；embedding+MLP/小GRU，分钟级；只模仿专家错误，无应对偏离机制 |
| ListNet | 2007 | Cao et al. ICML 2007 (ListNet) | 列表级损失：以交叉熵对齐 top-one 概率 P(y\|x)∝exp(score) 与专家标签分布，全候选softmax归一化 | 每步对合法英雄打分；专家 pick 单热 + 掩码 CE；用学习到的英雄 ID 表示替代手工特征；20 个(条件化)排序器 | 每态有唯一明显最优英雄时好；多个可比 pick 时单热标签误标有效备选，趋向平均化 | CPU 分钟级，等价多分类CE；仅单 pick 标签即可；无跨步依赖，除非编码进状态 |
| ListMLE | 2008 | Xia et al. ICML 2008 | Plackett–Luce 列表似然：对排序连乘 softmax(下一项\|剩余集)，全排列最大似然 | 若专家给有序偏好(优先级表)可拟合每槽完整排列；仅单 pick 时退化为掩码CE，但支持排序短名单 | 需真实有序专家偏好；纯 pick 得退化单元素列表→退化为BC。增益取决于标签丰富度 | 轻，每列表 O(k)；需超出单 pick 的分级标签；尾部排序敏感；强行造序会引噪 |
| LambdaMART | 2010 | Burges MSR-TR-2010-82 | 梯度提升树 + LambdaRank 梯度：按 NDCG 增量重加权成对梯度，直接优化排序指标；强表格排序器 | 每步用 GBDT 对合法英雄打分；专家 pick + 胜率标签训练；最强经典表格基线 | 中小表格数据+信息特征时强；特征无信息则失效——正是你先前负结果；无法自行学表示 | CPU 快(LightGBM/XGBoost)，秒–分钟，内存小；重新引入已失败的特征工程；不建模20步序列依赖 |
| Decision Transformer (DT) | 2021 | Chen et al. NeurIPS 2021, arXiv:2106.01345 | 对 (return, state, action) 元组做因果Transformer；以目标 return-to-go 为条件自回归生成动作；纯监督无critic | 20 个 pick 作 token；以目标胜率/return-to-go 为条件；每步采样英雄；BO 比分作额外 token。需 return 标签 | 需有意义且结构化的 return；return 无信息时往往不优于BC；需多任务/return 多样数据 | 小GPT(2–4层,d=128)；CPU 数小时(1e4–1e5局)；推理 O(20) 顺序步。已知负结果：return-to-go 无结构时 DT≈BC |
| Trajectory Transformer (beam) | 2021 | Janner et al. NeurIPS 2021, arXiv:2106.02039 | Transformer 建模轨迹分布；规划=对离散 token 做 beam search，以似然+累计回报打分；无显式策略 | 对20步 draft 做 beam：每步在合法掩码下扩展 top-B 部分 draft，按专家似然+预测胜率评分剪枝，产出完整阵容 | 局部误差级联且前瞻有收益时有效；若模型似然与胜率弱相关，beam 只优化模仿而非强度 | CPU 中等：B=10–100 ×20 步；小模型；推理重于BC但可离线。不完全信息下 beam 短视，无胜率保证 |
| Behavior Transformer (BeT) | 2022 | Shafiullah et al. NeurIPS 2022, arXiv:2206.11251 | 动作离散为 k 簇；Transformer 预测簇多项式 + 连续偏置；单模型建模多峰专家行为 | 英雄空间聚为 k 个原型组；先出模式分布再细化；捕捉"多个可行 pick"而非平均成糊 | 专家确实多峰(不同有效阵容)时胜出；数据近单峰时 k 模式加方差反害。必须消融 k | 中等；小Transformer+k-means；CPU可行；需≥1e4局估 k。离散英雄下偏置头意义有限，量化误差 |
| Diffusion Policy / Diffuser | 2022–2023 | Janner ICML 2022 arXiv:2205.09991; Chi RSS 2023 arXiv:2303.04137 | 学习状态条件动作 score/去噪器；Langevin/DDPM 迭代采样；训练稳定，多峰高维动作序列 | 对20英雄 one-hot 序列去噪(以 draft 态为条件)；每步钳制掩码；对手 pick 后重规划(receding horizon) | 多峰/连续动作强；离散100路 pick 上分类扩散成本增而未必优于掩码CE/BeT | 重：10–100 去噪步 ×20 槽，CPU 每决策秒级；掩码约束非平凡；已报增益来自机器人非BP，工程量大 |
| Mamba / 选择性SSM | 2023 | Gu & Dao COLM 2024, arXiv:2312.00752 | 输入依赖的选择性状态空间递推 + 硬件感知并行扫描；线性时序建模、常量状态推理、无注意力 | 替换Transformer骨干承载20步历史+整轮BO上下文；选择状态跨局携带对手适应；每步常量内存 | 优势需长上下文(数千token)；BP仅20 token几乎无益；除非每步特征流极丰富 | 线性复杂度但序列太短；CPU 扫描实现不成熟；无证据短序列上优于小GRU/Transformer。低优先级 |
| ReAct 式 LLM Agent | 2023 (ICLR) | Yao et al. ICLR 2023, arXiv:2210.03629 | 交错思维链与环境动作；LLM 观察 draft、推理反制、输出受约束动作；少样本提示，不更新权重 | 以 draft 历史+英雄/版本知识提示；受约束解码到合法英雄；推理对手阵容；scratchpad 承载BO系列上下文 | 适合作知识/语言先验(版本说明、版本叙事)，非校准策略；必须约束解码防非法 pick | 需 LLM 推理；7B 量化仍≥8GB，CPU 太慢，仅离线批量。幻觉、无样本效率保证，纯 pick 准确率大概率输BC |

## recommended_shortlist (先做这 3 个)

1. **Action-Masked BC (MBC/经典BC)** — 必须先有：最廉价的 sanity baseline，验证数据与合法性管线，作为一切方法的对照。
2. **ListNet** — 真正"超越特征"：英雄 ID 端到端表示 + 列表级目标，CPU 分钟级，直接针对手工特征失败；单 pick 标签即可。
3. **Behavior Transformer (BeT)** — 直击 BP 核心结构：一个状态有多个可行 pick，避免 BC 平均化；中等成本，k 可消融。

## family_notes

- 数学框架：20步 POMDP；BC 最大化 Σ log π(a_t|h_t)，列表损失(top-one CE / Plackett–Luce)在合法英雄集上归一化，DT 额外做 return 条件化。
- 负结果须尊重：return-to-go 无结构时 DT≈BC；离散 token 上扩散相对多峰CE/BeT 无明确增益；序列长20使 Mamba 线性优势消失；4c/8t 16GB 跑不动强 LLM。
- 手工特征已失败 → 优先英雄 ID 学习表示 + 列表目标(ListNet)，而非重新走 LambdaMART 特征路线。
- 条件消融清单：掩码 on/off、pointwise vs listwise CE、BeT k∈{2,4,8}、beam B∈{1,5,20}、return 条件 on/off、按局条件 on/off、训练集规模曲线。
- 共同盲区：这些方法全是"模仿"，不建模对手响应；在反事实/适应性 draft 上存在天花板，需靠数据增强或自博弈(超出本族)。
- 可部署排序：BC/ListNet > 小Transformer/BeT > beam search > diffusion/LLM。
- 评估别只看 loss：报每槽 top-1/top-k 准确率 + 下游胜率；按 BO3/5/7 与先手/后手分层。
