# 英雄关系决策先验库（design-intent decision priors）

> 2026-11-20。研究要求把深度关系标注**当作决策知识**，而不只是解释/教学素材。
> 产物：`data/kb/hero_relation_decision_priors_v1.jsonl`（804 条，来源与质检见
> `docs/hero_relation_llm_annotations_v2.md`）。

## 1. 它是什么知识

每条记录 = 一对英雄的**官方设计关系 + 机制链 + 触发条件 + 失效边界**。
在 BP 决策里，它回答的是：

- 这个候选英雄**为什么**可能克制/配合某个已出现的英雄；
- **什么局面下**这个关系成立（trigger）；
- **什么情况下**不能用，或材料本身没有说明（boundary）。

因此它是合法的**决策先验**：教练读它是为了「考虑什么、什么时候考虑」，
而不是「这场能涨几个百分点」。

## 2. 证据类型必须显式标注

| 字段 | 值 | 含义 |
|---|---|---|
| `knowledge_type` | `design_intent_decision_prior` | 官方设计意图 + 机制归纳 |
| `decision_use` | `consider_mechanism_and_conditions` | 用于候选机制的考虑与边界判断 |
| `empirical_effect_pp` / `empirical_sample_n` | `null` | **没有**实测胜率效应/样本量 |
| `confidence` | `design_evidence_medium_not_outcome_validated` | 设计证据中等，未被结果验证 |
| `never_claim` | `not_a_measured_win_rate_effect` | 不得当作已验证胜率提升 |

`evidence_quote` 是官网 note 的逐字连续子串；804/804 通过校验。
任何展示或下游使用都不得抹掉这些字段，也不得把机制语言翻译成「+X% 胜率」。

## 3. 两种合法用法

1. **人类决策辅助**：在候选建议旁展示该候选与场上英雄的机制链、触发与边界，
   让教练判断当前局面是否命中；这是「决策知识」的主要落点。
2. **模型决策先验（已测，阴性/有界）**：把机制标签转成候选级特征，
   在严格时间留出上检验 Top-3 增量。
   v37 原始二值关系无增量（ban −0.06pp、pick +0.61pp）；
   dev7 预注册实验的 24 维机制标签同样没有可测增益：
   `mech − official` ban −0.36pp [−1.89,+1.21]、pick −0.61pp [−1.40,+0.18]
   （97.5% CI，大场聚类），排除 ban >+1.21pp、pick >+0.18pp 的增益。
   因此**不接入模型决策链路**；这不撤销它作为教练侧决策知识的合法性。
   详见 [reports/dev7_relation_decision_prior.md](../reports/dev7_relation_decision_prior.md)。

## 4. 不合法用法

- 把 `causal_chain` 里的「高爆发」「容易切入」当作实测效果写进胜率模型；
- 把设计意图当作因果证据去解释为什么某阵容赢了；
- 在时间序列实验里直接抓 2026-11-18 的官网快照而不做 as-of 处理。

## 5. 复现

```bash
python -I scripts/build_decision_priors_kb.py
```
