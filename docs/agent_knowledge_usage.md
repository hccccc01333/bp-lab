# Agent 怎么使用知识：检索 → 边界核验 → 决策/引用

> 2026-11-20。研究问题：「agent 怎么使用知识？」。
> 本文给出并实现了一个**决策时**的知识消费路径，不再把知识库停在「存着」或「事后解释」。

## 1. 问题拆解

知识库本身不是决策：`data/kb/hero_relation_decision_priors_v1.jsonl`
只是 804 条设计意图记录。之前试过把它做成**数值特征**喂 selector，
dev7 预注册实验证明没有可测增益（ban −0.36pp [−1.89,+1.21]、
pick −0.61pp [−1.40,+0.18]，Bonferroni 97.5% CI）。
所以正确的问题不是「怎么把知识塞进特征」，而是：

> Agent 在出手的那一刻，怎样读到、检查并引用这些知识？

## 2. 实现的三步循环

### 2.1 检索（retrieve）

`src/kplbp/knowledge.py::DesignIntentKnowledge.retrieve(state, hero_id)`：

- 从当前可见局面取出我方/敌方已选英雄；
- 对每个候选，找三类关系：
  - `counter`：候选克制敌方已选（选人）/ 候选会打到我方已选（ban 保护）；
  - `countered`：敌方已选克制候选（风险提示）/ 我方已选被候选克制；
  - `duo`：候选与我方已选搭档（选人）/ 候选与敌方已选搭档（拆 combo）；
- **处理官网记录的单向性**：`A.countered_by B` 与 `B.counters A`
  是同一条关系，两种写法都检索（单元测试覆盖）；
- 结果按「匹配的可见英雄数 + 角色优先级」排序，默认取前 6 条。

### 2.2 边界核验（boundary check）

每条卡都带 `trigger` 和 `boundary`，以及 `empirical_effect_pp=null`。
`memo()` 把它们压缩成 agent 可读的短文本，并显式写明：

```
候选 X（设计意图决策先验，非胜率数字）
可见：我方 …；敌方 …；当前 选/ban。
- card_id｜role｜机制；触发 …；边界 …
  引证：官网 note 原文
注意：以上是官方设计意图+机制解释，不含实测胜率；按 boundary 判断当前局面是否命中。
```

检索层还硬拦截任何 `empirical_effect_pp` 非 null 的记录——
知识卡里永远不出现伪造的胜率数字。

### 2.3 决策/引用（deliberate）

`src/kplbp/knowledge_agent.py::decide()`：

- 输入：当前局面 + selector 的短名单（模型分）+ 每个候选的 memo；
- 用本机 OpenAI-compatible LLM API `LLM_MODEL`（`reasoning_effort=none`）做一次 deliberation；
- 强制输出 JSON：`hero_id`、`reason`、`used_card_ids`、`boundary_check`；
- 系统 prompt 明令：关系卡是设计意图、不是胜率；必须逐条检查 boundary；
  不命中就不能当理由；解析失败回退模型首选（不静默编造）。

## 3. 一次真实 trace

`reports/agent_knowledge_trace.json`（敌方已选廉颇 + 后羿，红方首抢）：

- 候选貂蝉检索到 `official_105_countered_by_2_141`
  （高机动规避廉颇控制，含触发/边界），
- 候选张良检索到两条 `countered` 卡（被廉颇/后羿打断大招），
- Agent 选了貂蝉，**引用了那条 counter 卡**，并在 `boundary_check` 里写明
  张良的两条卡因「当前是 BP 选人阶段，未满足已起手大招等触发条件」而不采用。

这正是「使用知识」的含义：不是分数加一点，而是**可见局面 → 取卡 → 核边界 →
决定要不要把它作为理由**。边界不相容时主动弃用，比无脑引用更重要。

## 4. 与现有模块的关系

- 不替换 selector；selector 仍出短名单，知识模块负责短名单上的 deliberation。
- 可以接在任何决策前端：BC selector、`explain.py` 的解释路由、或未来的 RL policy。
- 与 `docs/hero_relation_decision_priors.md` 的分工：那边定义知识是什么、
  不能声称什么；这边定义 agent 怎么消费。

## 5. 边界

- 这是**决策时知识使用机制**，不是「知识提升决策准确率」的证据；
  dev7 已把数值增益问题关掉。
- LLM deliberation 自身的质量未做大规模 A/B；本轮只交付可运行、可审计的
  检索 + 引用链路和一条真实 trace，不宣称胜率或 Top-3 提升。
- 官网快照 2026-11-18；正式时序实验需 as-of 对齐。

## 6. 复现

```bash
python -I scripts/test_agent_knowledge.py          # 检索/reciprocity/守卫单测
python -I scripts/demo_agent_knowledge_use.py      # 生成 reports/agent_knowledge_trace.json
```
