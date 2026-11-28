# PR #1 审计报告：AI 英雄关系批注 / 134 教练卡

> 2026-11-20。PR：`hccccc01333/kpl-bp-rl#1`
> `feat/ai-hero-relation-annotations-20261119`（draft，4 commits，+1,179）。
> 下载方式：`git fetch origin pull/1/head:pr1-review`，临时 worktree 检出，
> 4 个交付文件复制到 `reports/pr1_review/deliverables/` 后移除 worktree
> （分支 ref `pr1-review` 保留在本地）。
> 审计脚本 `scripts/audit_pr1_annotations.py` → `reports/pr1_review/audit.json`。

## 1. 交付内容

| 文件 | 实际内容 |
|---|---|
| `hero_relation_ai_annotations_v1.jsonl` | 804 条，官方 CSV 逐行转换 + 机制词表归类 + 摘要 |
| `hero_coach_cards_v1.jsonl` | 134 张卡，每英雄 2 克制 / 2 被克制 / 2 搭档 + 官方理由 |
| `annotate_hero_relations_llm.py` | 可选 OpenAI-compatible LLM 深度批注脚本（**本 PR 未执行**） |
| `hero_relation_ai_annotations_v1.md` | 字段定义、来源限制、复现命令 |

## 2. 质量审计（结果）

**忠实性：通过。**
- 804 条与 `data/kb/hero_relations_official.csv` 的 804 行逐条对应：
  `unmatched_rows=0`、`note_mismatch=0`、`url_mismatch=0`。
- 三类关系各 268 条；`counters` 方向 = source→other，`countered_by` 反向，
  `partner` 无方向；**方向错误 0**。
- 统计字段（`statistical_matchup_win_rate` / `statistical_combo_win_rate` /
  `statistical_sample_n` / `estimated_effect_pp`）**全部为 null**，
  `effect_validated_by_outcomes=false`：没有伪造胜率/样本量，这点诚实。
- 英雄 ID：134 个覆盖 133 个模型英雄；多出的 hero 646 在能力表/模型里不存在，
  其侧写为空（文档已自述）。
- 脚本可编译；校验严格（ID 集合、关系方向、逐字引证、最小解释长度、断点续写、
  可选第二模型复核）；密钥只读环境变量。**工程上写得不错。**

**内容与标题有落差。**
- `annotation_method`：`semantic_curated` 仅 **12** 条，
  `source_anchored_auto_v1` **792** 条。24 种 `primary_mechanism` 来自固定词表。
- 抽查 auto 记录：模板形如「X 针对 Y 的官方克制关系，初步机制归为「TAG」。证据要点：<官方 note 原文>」。
  即：**792 条是「原文 + 模板 + 机制标签」，不是 LLM 深度语义批注**；
  文档虽明说「本 PR 未执行第二阶段 LLM 标注」，但标题 `AI-annotated` 会误导。
- 2 对英雄同时互相克制（112↔152），属源数据固有矛盾，未做消歧。

## 3. 与项目已有证据的关系

- **底层数据不是新的**：`hero_relations_official.csv` 已在主仓库。
  项目已做过 v37 实验：把同样的 804 条转成 counter/duo 矩阵接进 selector，
  结果 ban **−0.06pp CI [−0.97,+0.91]**、pick **+0.61pp CI [−0.06,+1.27]**，
  都不显著；结论是官网关系与营地关系「高度冗余，不推荐单独接入」
  （`reports/selector_v37_official_relations.md`）。
- **增量只是文本**：机制标签 + 教练说明 + 卡片结构，没有新的统计量。
  本项目的解释路由（`src/kplbp/explain.py`）已有 win/duo/counter/binding/rel/capsim
  六通道；这批卡片可作为**自然语言解释素材**，但不是新的决策信号。
- **实证一致性（小检查，非判决）**：官方克制对在本地 counter 矩阵上的均值
  +0.059（随机 230 对 95% 带 [−0.034,+0.034]），正值比例 8.3%（随机 1.3–6.1%）；
  官方搭档对 duo 均值 0.183（随机带 [0.029,0.114]），正值比例 11.3%（随机 1.7–7.4%）。
  说明官方设计关系与实测共现**有弱但真实的对应**；但约 89% 的官方对在本地矩阵里
  取值为 0，即大多数关系没有可测的实证支撑。
- **时点风险**：官方 CSV 抓取于 2026-11-18，本地关系矩阵是 2026-11-07 快照；
  若用于时间序列实验必须做 as-of 对齐，否则重演本项目的泄漏事故。

## 4. 判定：**东西本身行；对当前目标用处有限**

- **行**：数据忠实、方向正确、不造假、脚本和文档都合格。
  作为「官方设计意图关系 + 解释文本」的参考知识库是干净可用的。
- **用处有限**：
  1. 决策侧：不能提升 selector——底层关系 v37 已测无增量，本 PR 无任何统计效应量；
  2. 模型侧：字段全 null，无法直接进训练/评估；
  3. 产品侧：用户已明确暂停产品化；
  4. 「AI 批注」目前名不副实，真正 LLM 标注要补 API 并执行脚本。
- **若要合并，建议**：改标题/文档口径为「source-anchored 官方关系批注」；
  定位为解释/教学 KB，不进决策链路；补跑脚本生成 v2 语义标注后,
  用教练盲评或专家抽查验证解释质量；补 hero 646 能力侧写；加 as-of 时间戳说明。
- **不建议**：以「提升 BP 决策/胜率」为理由合并。

产物：[机器审计](audit.json) · [抽样文本](sample_auto.txt) ·
[交付副本](deliverables/) · [审计脚本](../../scripts/audit_pr1_annotations.py)。

## 5. 后续：已补跑深度 LLM 标注（2026-11-20）

研究要求「跑这个 LM 标注、补齐侧写加说明、一定要有深度」。
已用本机 OpenAI-compatible LLM API 的 `LLM_MODEL` 对 804 条关系逐条生成深度语义标注，
含独立复核 pass 与确定性仲裁；全量 QC 通过：
804/804 条、逐字引证 804/804、机制链最小 164 汉字 / 均值 250.7 汉字、
每条至少 3 句、804 条机制链互不重复、统计字段仍全 null。
同时补齐英雄 646（刀锋宝贝）的能力侧写，附 7 条原文引证与「不声称」清单。
详见 [docs/hero_relation_llm_annotations_v2.md](../../docs/hero_relation_llm_annotations_v2.md)、
[llm_qc.json](llm_qc.json)、[产物目录](deliverables/)。

**口径更新（研究要求）**：这批标注应**当作决策知识**——
已重定位为教练侧「设计意图决策先验」（`data/kb/hero_relation_decision_priors_v1.jsonl`，
机制链 + 触发 + 边界 + 显式证据类型），不是「只是解释/教学」。
统计字段仍为 null。但**模型决策特征**是另一个问题：dev7 预注册实验显示
24 维机制标签相对 v37 没有可测增量（ban −0.36pp [−1.89,+1.21]、
pick −0.61pp [−1.40,+0.18]），按规则为有界结论，故不接模型决策链路。
两者不矛盾：教练侧决策知识合法，模型侧增量未证实。
详见 `docs/hero_relation_decision_priors.md` 与 `reports/dev7_relation_decision_prior.md`。
