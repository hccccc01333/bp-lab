# PR#1 深度语义标注 v2（本地执行版）

> 2026-11-20。已授权用本机 OpenAI-compatible LLM API 套餐的 `LLM_MODEL` 跑 PR#1 提供的标注脚本，
> 并要求「一定要有深度」。本文记录执行口径、校验与边界。
> 产物：`reports/pr1_review/deliverables/hero_relation_ai_semantic_v2.jsonl`。

## 1. 与 PR#1 原版的区别

PR#1 只交付了 804 条 `source_anchored_auto_v1`（官方原文 + 词表机制标签 + 模板句）
和 12 条人工 curated；LLM 脚本只提交、未执行。本轮：

- 真正执行了 134 英雄 × 6 关系 = 804 条逐条语义标注；
- 每条包含 `mechanism`、`causal_chain`（≥80 汉字、≥2 句）、`trigger`、`boundary`
  （各 ≥20 汉字）、逐字 `evidence_quote`、`mechanism_tags`；
- 每条经过独立复核 pass（同一网关模型、不同审查 prompt），
  并对审稿人的判定做确定性仲裁（逐字引证/方向由本地字符串校验裁决）。

## 2. 执行环境（不写密钥）

- 网关：`https://api.openai.com/v1`；模型：`LLM_MODEL`。
- 凭证：环境变量 `LLM_API_KEY`（也支持 `OPENAI_API_KEY`），
  由 `scripts/run_llm_annotation.py` 读取后仅注入进程环境变量，不打印、不落盘。
- 网关使用标准 Bearer 认证头。
- `LLM_MODEL` 默认会把全部 token 用在 reasoning，导致 `content` 为空；
  必须传 `reasoning_effort: "none"`（已固化在 runner 里）。

## 3. 深度约束（结果前写死）

`scripts/annotate_hero_relations_llm.py` 的 `SYSTEM` 与 `validate()`：

- 机制链必须点名具体技能、说明作用对象与弱点、触发局面、失效条件；
- `causal_chain` ≥80 汉字且至少 2 个句号/分号，且不得是官方 note 的复述；
- `trigger`/`boundary` 各 ≥20 汉字，禁止「视情况而定」「无」类空话；
- `evidence_quote` 必须是官方 note 的逐字连续子串；
- 禁止编造胜率、样本量、效应量；所有统计字段保持 null。

## 4. 复现

```bash
# 小样本验质（1 英雄，含复核）
python -I scripts/run_llm_annotation.py --limit-heroes 1 \
  --critic-model LLM_MODEL --out reports/pr1_review/deliverables/llm_smoke2.jsonl

# 全量（4 分片并行，断点续写靠同一 --out）
python -I scripts/run_llm_annotation.py --offset 0 --limit-heroes 34 \
  --critic-model LLM_MODEL --out reports/pr1_review/deliverables/llm_shard_0.jsonl
# offset 34 / 68 / 102 同理

# 合并与质检
python -I scripts/merge_and_qc_pr1_llm.py
```

## 5. 英雄 646 侧写补齐

见 `reports/pr1_review/deliverables/hero_profile_supplement_v1.jsonl` 与
`hero_capabilities_134.patch.csv`。刀锋宝贝 2026-11-17 上线，晚于 133 英雄能力表；
侧写从官方关系 note、技能名、分路材料归纳：爆发/切入/收割=1，控制=0
（partner note 明说「缺失控制留人能力」），机动不给 1（材料里的高机动是韩信的属性）。
每条标签附原文引证，置信度 medium，不写入任何胜率数值。

## 6. 结果（全量，QC 通过）

`reports/pr1_review/llm_qc.json`：

| 检查 | 结果 |
|---|---|
| 标注条数 / 期望 | **804 / 804**，缺 0、重复 0 |
| 关系分布 | counters 268 / countered_by 268 / partner 268 |
| 英雄覆盖 | 134 |
| 逐字引证 | **804/804** 是官方 note 的连续子串 |
| 方向/ID 一致 | **804/804** |
| `causal_chain` 汉字数 | 最小 **164**、均值 **250.7**；每个至少 3 句 |
| `trigger` / `boundary` 汉字数 | 均值 **47.2** / **57.7** |
| 不重复的机制链 | **804 / 804**（无模板复用） |
| 统计字段 | 全部 null（`outcome_validated=false`） |
| 复核器标记但本地确定性校验通过 | 6 条（全部来自英雄 170；复核器自相矛盾地称「无硬错误」却判 fail） |

抽样可见具体技能名、触发时机、失效条件与「材料未说明」边界，
例如英雄 183 的「雅典娜护盾免控打断兰陵王二技能二段」条目。
脚本运行中出现过 8 个英雄失败（重复 ID、模型 JSON 破损、过严的 4 字引证门槛、
复核器误报）；加入 3 次生成重试、确定性仲裁与短 note 引证修正后全部补齐。

## 7. 边界

- 这是**官方设计意图的机制解释**，不是实测胜率证据；统计字段仍为 null。
- 独立复核是同一模型的不同 prompt pass，不等于第二家模型或教练审核。
- 官方 CSV 抓取于 2026-11-18，若用于时间序列实验必须做 as-of 对齐。
- 产物已按项目需求重定位为**教练侧决策知识**（设计意图决策先验），
  见 `docs/hero_relation_decision_priors.md`；dev7 预注册实验显示机制标签
  作为模型特征无可测增量，故不接入 selector / reward / 线上 BP 规则。
