# 预注册：RAG+LLM 语义 tie-break 能否提升 selector 与教练动作的一致率（结果前写定）

> 写定时间：2026-11-20（Asia/Shanghai）。状态：**预注册（未运行任何结果数字）**。
> 本轮唯一问题：**在 selector 高熵（Top-1/Top-2 接近）的决策上，用 RAG+LLM 在短名单内做语义 tie-break，
> 是否比 selector 自身提高「与教练实际动作的一致率」？**
> 这是研究性检验，不改部署、不改 selector/checkpoint、不改 README 结论。

---

## 1. 背景与动机（为什么只在高熵手上试）

- selector v29np 在 2026-11 纯 OOS 的短名单内已榨干统计先验（Top-3 ban 49.1% / pick 42.0%，见
  `reports/forward_selector_nov_v29np_fixed.json`）。低熵手的 Top-1 是统计最优，LLM 没有理由覆盖它——
  裁判实验（`reports/judge_as_ruler_results.md`）已证明：另一套目标在 selector 选中教练时仍换人 **75.9%**，
  覆盖只会破坏对齐。
- LLM 的潜在增量是**语义/机制理解**（英雄关系、设计意图、版本边界），这是 selector 44 维数字特征里没有的信息。
  但 dev7 把它数值化插进 selector 是零/负增益（ban −0.36pp、pick −0.61pp）。
  本轮改用**决策时 RAG 消费**（`docs/agent_knowledge_usage.md` 的检索→边界核验→引用链路），
  且**只在统计先验模糊的高熵手上**启用，检验语义信息是否在困难决策上带来增量。

---

## 2. 固定集与数据（不因结果调整）

- **评测集**：2026-11 纯 OOS，8 个大场 / 44 局 / **880 个有效决策**（与 forward OOS 同集），
  事实与状态来自 `reports/bo7_blind_states_oos.json`，逐手动作标签为状态里的 `actual`（中文名→hero_id，
  用 `data/processed/heroes.parquet` 的 `hero_name→hero_id` 映射，已核验）。
- **selector 分数**：从冻结 selector（v29 ban=attn / v29np pick=mlp，同部署）对 880 个决策重算
  softmax 概率，取每手**合法候选内**的概率向量；记录 Top-1、Top-2 的英雄 id 与概率。
  - 复用 `scripts/experiment_selector_forward_oos.py` 的 11 月 base logits 重建逻辑与候选池构造
    （wide + 构成 + drop_player），不重新训练、不重新拟合任何参数。
  - **分数口径校验（2026-11-20 结果前修订，已记录原因）**：原稿要求与 `forward_selector_nov_v29np_fixed.json`
    的 Top-3 对齐，但该文件是另一批 620 决策的产物（Top-3≈45–49%），与本协议所用的
    `bo7_blind_states_oos.json`（880 决策）**不是同一集合**。用部署 serve 路径（SeqBlendRuntime +
    SelectorAssist.topk，与 `forward_nov.py`/`bo7_blind_20261119.py` 同法）在该 states 上重算，
    得到 Top-3≈**35.45%**，与 README 头条盲测 OOS 数字（35.6%）一致，证明该口径正确。
    故校验对象改为：重算 Top-3 必须落在 35%±3pp 内；否则记为阻塞并如实报告，不用不一致的分数产出数字。
    此修订发生在任何臂结果产生之前，仅为纠正参照物，不改变假设、指标或判据。
- **知识源**：`data/kb/hero_relation_decision_priors_v1.jsonl` 的 **804 张官方设计意图关系卡**
  （counter / countered / duo，含 trigger / boundary / mechanism），复用 `src/kplbp/knowledge.py` 的检索与
  `memo()`（已硬拦截 `empirical_effect_pp` 非 null，不会出现伪造胜率）。本轮**不**把 BP 大典 COT 笔记当知识卡
  （它是方法论，不是逐局面可引用的关系证据；且原 doc 链接已失效未获取）。

---

## 3. 臂与分层（唯一变量 = 高熵手上的 tie-break 规则）

**熵分层（在看到任何结果前按分数定义）**：对每个决策计算
`margin = P(Top-1) − P(Top-2)`（合法候选内 softmax 概率差），
- **高熵层** = margin 最小的 **top 25%** 决策（约 220 手）；
- **低熵层** = 其余 75%（仅作对照描述，不做 tie-break）。
阈值（25% 分位）由分数分布一次性确定，不因结果调整。

**三臂（只在高熵层的短名单内生效）**：
- **S0 基线**：selector Top-1（即 `argmax P`）。
- **S1 RAG-LLM tie-break**：把高熵手 Top-1 与 Top-2 两张候选卡（各取检索到的前 3 条 memo）喂给 LLM
  （`knowledge_agent` 同款 `LLM_MODEL`，temperature 0.15，reasoning_effort=none）；
  **强制 LLM 只能在 {Top-1, Top-2} 两个 id 里二选一**，输出 JSON `{choice, reason, used_card_ids, boundary_check}`；
  解析失败/非合法 id → 回退 S0（与现有 knowledge_agent 同守卫）。
- **S2 安慰剂**：在 {Top-1, Top-2} 里用固定种子随机选一个（与 S1 同样的「二选一」结构，但没有语义信息）。

**关键约束**：LLM 不接触 Top-3 及以外的候选，不能输出短名单外的英雄；
它只在 selector 自己已经并列的两个候选之间做选择，因此即使完全失败，最坏也只是随机二选一（≈S2），
不会重演「覆盖 selector 换人」的坑。

---

## 4. 指标与判定规则（运行前锁定）

- **主指标**：高熵层内「与教练实际动作 Top-1 一致率」。
- **主对比**：`Δ1 = S1 − S0`（RAG-LLM vs selector 基线）；
  **安慰剂对照**：`Δ2 = S1 − S2`（检验语义信息是否真的起作用，而非二选一结构本身）。
- **统计**：按 match（大场）聚类 bootstrap 2000 次，报告 95% CI；同时报告低熵层 S0 的一致率作参照。
- **正向判定（两条同时成立才算）**：
  (a) `Δ1 > 0` 且 95% CI 下界 > 0；
  (b) `Δ2 > 0` 且 95% CI 下界 > 0（即显著优于随机二选一安慰剂）。
- **无正向 / 关闭规则**：任一条件不满足 → 记为「未证实 RAG-LLM 在高熵手有增益」，本轮关闭该检验线，
  不进入部署、不做第二轮调参。若 Δ1 显著为负 → 记为「有害」，同样关闭。

---

## 5. 边界

1. 指标是**与教练动作一致率**（模仿），不是胜率；不得表述为「LLM 提升 BP 胜率」。
2. 只覆盖 2026-11 单一 OOS 月、8 个大场；高熵层约 220 手，统计功效有限，CI 可能较宽。
3. 只做 pick 阶段主判定；ban 阶段若时间允许做探索性报告，不参与主判定。
4. LLM 单次调用有成本与延迟；220 手 × 1 次调用 ≈ 220 次 API，需在预算内完成，超限则按比例抽样并如实报告。
5. 不修改 selector、不修改 knowledge.py/knowledge_agent.py、不修改任何既有报告与 README；
   只新建本协议、新脚本、新结果文件。
6. 若 selector 概率重算与既有 forward 的 `sel` 不一致，记为阻塞，不产出数字。

---

## 6. 产物与复现

```
docs/prereg_rag_llm_tiebreak.md
scripts/experiment_rag_llm_tiebreak.py
reports/rag_llm_tiebreak_results.json
reports/rag_llm_tiebreak_results.md
```

```bash
.venv_llm\Scripts\python.exe scripts/experiment_rag_llm_tiebreak.py --phase pick
```
