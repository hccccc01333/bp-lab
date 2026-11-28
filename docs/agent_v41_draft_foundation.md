# v41 预注册协议：BP 专用小模型（Draft Foundation Model）的第一轮判定实验

> **更新（2026-11-20）**：临时转向 到 Qwen3-0.6B LoRA 受限候选路线，
> 第一轮实验已完成且为**负面结果**（Top-3 低于随机、落后 selector ~35pp），详见
> [reports/llm_bp_finetune.md](../reports/llm_bp_finetune.md)。该结果对应本文 §0
> "B0 失败则上语言模型路线关闭"的预判。以下协议正文保持原样，作为历史预注册记录。
>
> **状态：协议已写死，代码未实现，结果未产生。** 本文的目的不是宣布新模型，
> 而是在任何训练开始之前，先把"什么结果算赢、什么结果算输、输了就停"写清楚。
> 本项目近期的教训正是：先看结果再定部署，会把 n=332 的 +3.6pp 当成真收益
> （后来在 n=440 上只剩 +0.23pp，见 [docs/DEPLOYMENT.md](DEPLOYMENT.md)）。
>
> 前序：[FINAL_WRAPUP.md](FINAL_WRAPUP.md)、[selector_loto_protocol.md](selector_loto_protocol.md)、
> [agent_v32_phase.md](agent_v32_phase.md)、[DEPLOYMENT.md](DEPLOYMENT.md)。

---

## 0. 一句话

**先判定"容量是不是瓶颈"和"候选覆盖能不能涨"，再谈机制知识、搜索蒸馏与 BO7 资源规划。**
如果 B0 失败，整条"换更大模型 / 上语言模型 / 蒸馏搜索"的路线直接关闭，不进入后续实验。

---

## 1. 为什么必须先做这两个判定

提出的小模型方案（10M–100M 专用 Transformer / Qwen3-0.6B LoRA，三阶段：
机制预训练 → 职业 BP SFT → 搜索偏好蒸馏）在方向上成立，但其中四个前提已经被本项目实测否决：

| 方案中的前提 | 项目已有证据 | 结论 |
|---|---|---|
| v31/v29 是当前基线 | v31raw 的 ban 头已于 11-18 晚回退，当前部署是 [selector_v29_ens_ban.pt](../runs/selector_v29_ens_ban.pt) + [selector_v29np_ens_pick.pt](../runs/selector_v29np_ens_pick.pt)（[docs/DEPLOYMENT.md](DEPLOYMENT.md)） | 基线改为 v29 / v29np |
| 阶段一：英雄机制/关系能作为预训练信号 | v14 关系 +0.73pp 但不部署；v31 能力 19 维、16 维交互、v37 官方关系、v32 相位全部关闭；v32 线性探针"只有相位"= 16.97%，候选池随机 ≈17%（[docs/agent_v32_phase.md:123](agent_v32_phase.md#L123)） | 同等标签下换模型不会凭空产生信号 |
| 阶段三：用可信搜索结果做蒸馏标签 | MCTS rerank 专家 Top-3 78.8% → 63.5%（候选覆盖集）；v18 rollout rerank 9.75/27.75 < 纯 BC 16.50/37.00；v17 Q-head 单独 Top-1 2.12%（[README.md:81](../README.md#L81)） | teacher 的胜负 Q 在事实动作数据里不可识别（阵容 AUC 0.61 ≈ Elo-only 0.615），蒸馏前提目前不成立 |
| BO7 机会成本可学习 | series DP 口径正确（[reports/series_value_dp.md](../reports/series_value_dp.md)），但 aware vs greedy 系列赛胜率 50.0% [43.2, 57.3]，comfort-aware 模拟器 AUC 0.6084 → 0.6081（[reports/series_counterfactual.md](../reports/series_counterfactual.md)） | 没有可用的胜负标签；只能做固定 p 反事实场景 |

因此本轮只问两个前置问题：

- **DQ1（容量）**：在同一份 BC 标签、同一评估协议下，30M 专用 Transformer 是否优于现有十万/百万参数级的序列基座？
- **DQ2（覆盖）**：新模型作为候选生成器，能否提高"教练动作在 top-15 里"的比例？

只有 DQ1 与 DQ2 都通过，才进入 C'（关系约束）与 D'（BO7 固定场景头）。
Top-1 长期钉在 29.5 / 23.5，本项目已判定为**信息上限**；任何实验都不以 Top-1 提升作为部署依据。

---

## 2. 统一评估协议（四个实验共用，不得按结果修改）

沿用 LOTO 协议（[docs/selector_loto_protocol.md](selector_loto_protocol.md)），这是本项目目前唯一能给出稳定判定的尺子：

1. **切分**：8 个 5-Ban 赛事（25 春/夏/年总/冬杯，26 春/挑战者杯/夏/年总）。每折 6 个训练 + 1 个验证（早停）+ 1 个测试；不跨月切分。
2. **forward-chain 复核**：6 折，只用测试赛事之前的数据训练；这是与部署相关的口径。
3. **配对**：同一折、同一批决策上比较 `config − baseline`；绝对 Top-3 因候选池 as-of 泄漏不可跨折比较。
4. **聚类 bootstrap**：以**赛事**为单位重采样 5,000 次得到 95% CI，不对决策重采样（后者会把同赛事内相关当独立信息）。
5. **预算**：每配置 2 seed（42/43），每 seed 固定 250 optimizer step，batch 256，val 每 25 step 早停——与现有 LOTO 同量级（[scripts/experiment_loto_selector.py](../scripts/experiment_loto_selector.py)）。
6. **多重检验**：本轮共有 4 个主问题（B0/B1/C'/D'），任一"通过"的置信下界按 Bonferroni 口径需 > 0（即 α=0.05/4 对应的双侧区间下界仍 > 0）；边缘 CI 一律判为噪声。
7. **正结果必做对照**：任何正增益都要补 `--label-shuffle`（打乱英雄→特征/标签映射）与 4 seed 复核，否则不部署。
8. **硬件**：GTX 1650 4GB；训练默认 CPU 友好预算（`torch.set_num_threads(1)`，线性裁判/无重模拟器），30M 模型在此预算内可跑。不在 4GB 卡上同时叠 1.7B 模型与长序列。

> 预注册声明：上述 1–8 条与下面各实验的决策规则，在看任何实验结果**之前**固定。
> 允许在结果出来前修改脚本 bug，但必须在本文件"变更记录"小节写明改动和时间；
> 结果出来后只按规则判定，不允许调整阈值、换指标或追加"事后子集"。

---

## 3. 实验 B0：容量判定（最先做，一票否决）

### 3.1 问题

同一份 BC 标签下，把基座从现有序列模型放大到约 **30M 参数**（初始试验规模，不是最优值），
能否提升对教练下一手的预测？

### 3.2 输入 / 输出

复用现有 `SeqSample` / `seq.to_data` 数据结构，不引入新数据源：

- 当前决策状态：英雄可用掩码、双方 Pick/Ban、双方系列赛已用池、阶段（ban/pick 与轮次）、局数、比分、阵营、patch descriptor；
- 前缀动作序列：`(hero, ban/pick, side, step)`；
- 选手/阵容特征：仅在 as-of 可用的部分（11 月玩家特征退化为常数的坑已在 [FINAL_WRAPUP.md](FINAL_WRAPUP.md) 记录，B0 默认 **不带玩家特征**）；
- **合法动作由规则引擎给出**（`DraftState` 的 mask），模型只在合法集合内打分，不能自己决定合法性。

输出：合法英雄的 logits 分布；BC 交叉熵 + 与 v9/v12 相同的 hard-negative ranking loss（λ=0.2）。

### 3.3 对照臂

| 臂 | 模型 | 目的 |
|---|---|---|
| S | 现有序列基座（`SeqDraftPolicy`，d_model 48–64 / 2 层） | **同数据同协议重训**，隔离"容量"这一变量 |
| L | 30M 专用 Transformer（更深/更宽 + 分层注意力，参数量约为 S 的 30–100 倍） | 待判定 |
| F | 冻结 v9/v12 base logits | 部署相关性参照（带 as-of 泄漏，只报告不判定） |

必须重训 S 而不是直接引用冻结 v9/v12：LOTO 的早期折里，冻结基座已经见过测试赛事，
直接比会把泄漏优势算成基线优势。F 只作为"新模型相对当前线上基座差多少"的描述性参照。

### 3.4 指标与判定规则

主指标：配对 Top-3 hit 差（ban / pick 分开报告，再报合并）；辅助：coverage@15、log loss、校准。

**B0 通过，当且仅当**：

1. L 在 ≥6/8 折上 Top-3 优于 S（符号检验）；
2. 赛事级 cluster bootstrap 的配对 Top-3 差 95% CI 下界 > 0（按 §2 第 6 条的 Bonferroni 口径）；
3. forward-chain 6 折 sign ≥ 4/6 且 CI 下界 ≥ 0；
4. label-shuffle 对照把增益打回 ±1pp 内。

**B0 未通过的处理**：关闭"容量不足"假设，不进入 B1 的部署版、不进入 Qwen LoRA（方案中的 E）。
保留结论写作负结果文档，类似 [docs/agent_v17_q_head.md](agent_v17_q_head.md)、[docs/agent_v32_phase.md](agent_v32_phase.md)。

### 3.5 为什么先看容量再看知识

现有 v12 的 d_model 只有 48–64、2 层，若 30M 模型在同标签下都打不过它，
说明瓶颈在标签质量（教练私有信息、版本混杂、胜负不可识别），不在网络容量；
此时给模型加关系/能力/搜索标签，只会以更大的容量拟合同样的噪声——v31 的 +3.6pp→+0.23pp 就是这个机制。

---

## 4. 实验 B1：候选覆盖闸门（B0 通过后）

### 4.1 问题

新基座能否让"教练真实动作"出现在候选池里？这是 selector 变现的上限：
Top-3 = 覆盖 × 捕获率（[reports/selector_v29.md:70](../reports/selector_v29.md#L70)）。

### 4.2 基线数字（2026-10 留出，必须同口径复现后再比）

| 池 | 候选数 | 覆盖 ban / pick |
|---|---:|---:|
| v12∪v9 top-5（当前 base 池参照） | 6.3 | 62.8 / 60.2 |
| v12∪v9 top-15（当前部署 wide 池） | 17.1 | **87.6 / 85.2** |
| v25 的 27 候选池 | 27.1 | 90.7 / —（历史消融，不是部署配置） |

> 90.7% 属于 v25 的 27 候选池（历史消融），不是当前部署配置；
> 当前 wide 池是 87.6 / 85.2。判定用后者。

### 4.3 指标与判定规则

- `cov_new15`：教练动作在新模型 top-15 内的比例；
- `cov_union15`：在 `new top-15 ∪ v12 top-15` 内的比例；
- 同时报告平均候选数（避免靠堆候选数刷覆盖）。

**B1 通过，当且仅当**：在 2026-10 留出上 `cov_new15 ≥ cov_v12_15`（同决策配对，CI 下界 ≥ −0.5pp），
且 `cov_union15` 不低于当前 wide 池 1pp 以上。

**未通过**：新基座不能替换现有 base，B0 的模型即使 Top-3 更高也不部署；
可作为补充先验与 v12 融合再测（融合本身也要走 §2 协议）。

---

## 5. 实验 C'：关系作为单调性约束，而不是学习标签

### 5.1 前提检查（先做，可能直接关闭本实验）

v14（营地实测关系）、v37（官网 804 条设计意图关系）、v31（19 维能力）已在 LOTO 下关闭。
只有当 C' 的约束形式**确实不同于**这些已试过的"加特征"时，才值得跑：
本实验不加特征维度，而是把关系写成对候选分数的**结构约束**。

### 5.2 约束集（预注册，共 3 条）

| 编号 | 约束 | 数据来源 | 可验证方式 |
|---|---|---|---|
| A1 | 缺口单调性：我方已有 k 个前排时，再选前排的 deny 价值关于 k 非增 | [hero_capabilities_133.csv](../data/kb/hero_capabilities_133.csv)（8 维核心能力） | 随机合法状态 10,000 个，检查单调性违例率 = 0 |
| A2 | 方向一致性：官网"压制/被压制"边的符号在同源表内自洽 | [hero_relations_official.csv](../data/kb/hero_relations_official.csv)（804 条） | 同源边一致性检查；与实测关系不混用 |
| A3 | 分路饱和：第 5 个同分路 pick 的构成增益 ≤ 第 2 个 | [heroes.parquet](../data/processed/heroes.parquet) 分路映射 | 构造状态穷举，违例率 = 0 |

注意 v32 修过的索引 bug：`prefix_heroes` 存的是 `table.hero_ids` 的下标，必须先映射成 hero id 再查能力表，
否则交互列全 0（[docs/agent_v32_phase.md:143](agent_v32_phase.md#L143)）。C' 的实现必须先过这个回归测试。

### 5.3 判定规则

1. 三条约束的违例率必须为 0（这是结构正确性，不是统计检验）；
2. 在 B0/B1 通过的基座上，约束 ON vs OFF 的 LOTO 配对 Top-3 满足 §2 全部规则（≥6/8、CI 下界 > 0、forward sign ≥4/6、label-shuffle 通过）；
3. 任一约束单独不过，则整组不部署（不做事后挑选通过的约束）。

---

## 6. 实验 D'：BO7 机会成本头（固定 p 反事实，不碰胜负标签）

### 6.1 数据构造

用 `kplbp.env.series_value` 的 DP（`series_win_prob` / `game_marginal`）生成**确定性的固定场景集**，
覆盖比分 0-0 至 3-3、各局 p ∈ {0.45, 0.50, 0.55, 0.60}、已消耗英雄池的若干代表状态。
标签是 DP 给出的边际价值（例如 3-3 时赢一局值 0.45，0-0 时值 0.136），**不是历史胜负**（v17 已证明不可识别）。

场景集必须先生成、冻结 SHA256，再训练；测试只在冻结场景集 + 真实 BP 决策的 LOTO 上进行。

### 6.2 判定规则

1. 场景集上 MSE / 排序相关达到预先写死的阈值（**附录尚未写**：场景集生成后、训练前补写阈值并记入 §10 变更记录）；
2. 真实 BP 决策上，D' 接入候选打分后的 LOTO 配对 Top-3 满足 §2 全部规则；
3. 若只在场景集上好、真实决策上无增益：**不部署为排序特征**，降级为解释/可视化工具
   （与 v32 对相位数据的处置一致，见 [docs/agent_v32_phase.md:211](agent_v32_phase.md#L211)）。

---

## 7. 明确不做（已证伪清单，避免重跑）

| 已关闭的线 | 证据 |
|---|---|
| Q(s,a) 直接学真实胜负 | v17：单独 Top-1 2.12%，融合后 Top-3 降到 39.21% |
| MCTS / rollout rerank | Top-3 78.8%→63.5%；v18 9.75/27.75 < BC 16.50/37.00 |
| 能力特征家族（raw / own_opp / 滚动队伍风格） | LOTO 8 赛事 + forward 6 折全部不通过，ban 头已回退 |
| 相位 / 时段强度特征 | 只有相位时 Top-3 16.97% ≈ 随机 17% |
| 细阶段头、hard-negative 过滤、LambdaRank、集成温度 | v29 负结果清单（[docs/agent_v29_wide_pool.md:48](agent_v29_wide_pool.md#L48)） |
| comfort-aware 胜负模拟器 | AUC 0.6084 → 0.6081，路径关闭 |
| Qwen3-1.7B / 4B 本地微调 | 4GB 显存不适配，且 B0 未证明容量是瓶颈前无理由上 |

---

## 8. 执行顺序与停止条件

```
B0（容量判定）
 ├─ 失败 → 关闭整条换模型/语言模型/蒸馏路线，写负结果文档，停止
 └─ 通过 → B1（覆盖闸门）
            ├─ 失败 → 新基座只做补充先验，不替换部署；停止
            └─ 通过 → C'（关系约束） → D'（BO7 固定场景）
                        └─ 各自按 §5.3 / §6.2 判定；不通过就不部署
```

任何一步失败都**不**顺延到下一步的"部署"结论，只能写作独立研究结论。

---

## 9. 待实现产物（脚本目前不存在，先列接口）

| 脚本（待实现） | 作用 | 产物 |
|---|---|---|
| `scripts/experiment_draft_foundation.py` | B0：S/L/F 三臂 LOTO + forward + bootstrap + shuffle | `reports/draft_foundation_b0.json/.md` |
| `scripts/evaluate_base_coverage.py` | B1：cov_new15 / cov_union15 / 候选数 | `reports/draft_foundation_b1.json` |
| `scripts/check_relation_axioms.py` | C'：A1–A3 违例率与索引回归测试 | `reports/draft_foundation_c_axioms.json` |
| `scripts/experiment_series_head.py` | D'：固定场景集生成 + 冻结 SHA256 + 训练/评估 | `reports/draft_foundation_d.json` |

实现时必须复用 [selector_loto_cache.pt](../runs/selector_loto_cache.pt)、
[selector_loto_rows.pt](../runs/selector_loto_rows.pt)、
[experiment_loto_selector.py](../scripts/experiment_loto_selector.py) 的 `make_splits` / `fit_steps` / bootstrap 逻辑，
避免新脚本自带一套口径。

---

## 10. 变更记录

| 日期 | 变更 | 原因 |
|---|---|---|
| 2026-11-19 | 初版协议 | 在看任何 v41 实验结果之前写死 |
| 2026-11-19 | 实现 `scripts/experiment_draft_foundation.py` 与 `src/kplbp/models/draft_foundation.py`；L 臂按 §3.3 的“分层注意力”实现为 128d/2L token 编码器 + 4 个 learned slot 的 512d/8L 深栈（28.36M 参数），S 臂为 `SeqDraftPolicy` 同构 104K 参数 | 协议 §2.8 的 GTX 1650 在本机不可用（torch 2.14.0+cpu）；该实现保持参数量与 BC 标签不变，只把深栈作用在 4 个 slot 而非 21 个 token 上，使 CPU 单步从 11.4s 降到 3.6s |
| 2026-11-19 | 早停验证集固定抽样 3000 决策（协议只固定 val 赛事与 25-step 频率，未固定 val 决策数） | 同上，避免每个 28M run 多花约 5 分钟在 val 上 |
| 2026-11-19 | 首轮选择使用 1 seed（42），跑完整 8 LOTO + 6 forward 折 + label-shuffle；若 B0 各项通过，必须补 42/43 双 seed（及正结果 4 seed）复核后才可进入 B1 或部署结论 | 本机 CPU 上精确双 seed 预算约 17 小时；阈值、指标、判定规则均未修改，1-seed 结果只作为初筛 |
