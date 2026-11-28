# 英雄关系 AI 批注 V1

## 目的

把官网英雄克制、被克制、最佳搭档，转成有来源、有方向、机制标签、因果说明的 BP 关系知识库。**不能将机制推断当作真实胜率。**

## 实际数据

| 文件 | 内容 |
|---|---|
| data/kb/hero_relation_ai_annotations_v1.jsonl | 804 条官方关系，含关系方向、能力侧写、机制、批注和原始理由 |
| data/kb/hero_coach_cards_v1.jsonl | 134 张英雄关系卡，每个英雄各 2 条克制、2 条被克制、2 条官方搭档 |
| scripts/annotate_hero_relations_llm.py | 基于源材料的 LLM 逐英雄深层语义标注，支持可选独立模型复核 |

输入来自仓库现有的官方英雄关系 CSV、133 英雄能力标签 CSV 和官方能力/技能名称 CSV。

### 覆盖与诚实口径

- 全部 804 条已生成记录，官方三类关系各 268 条，覆盖 134 名英雄。
- 12 条做了具体因果链语义批注，标为 semantic_curated。
- 其余 792 条是原文锚定的机制词表归类和摘要，标为 source_anchored_auto_v1。
- 其中 56 条不能通过 V1 词表精细归类：保留原文，没有凭空添加能力机制。
- 不得声称这 804 条已经全部被大模型逐条完成深度审查。
- 源 CSV 的最新英雄比能力标签文件多 1 个，因此对应英雄侧写可能为空。

### 关系方向

- counters：来源英雄克制目标英雄。
- countered_by：目标英雄克制来源英雄。attacker / defender 已按该方向填写。
- partner：两英雄官方推荐协同，无克制攻击方概念。

官方文字是设计/推荐证据，不是因果胜率效果。统计相关字段保留 null，而非填写估计值或 0。

## 如何批量生成逐条语义解释

脚本使用 OpenAI-compatible Chat Completions 协议，密钥只从 ANNOTATOR_API_KEY 环境变量读取。

Windows PowerShell 示例：

    $env:ANNOTATOR_API_KEY = "your-key"
    $env:ANNOTATOR_BASE_URL = "https://api.deepseek.com/v1"
    python -I scripts/annotate_hero_relations_llm.py --model deepseek-chat --limit-heroes 3

完整 134 英雄与可选的第二模型证据复核：

    python -I scripts/annotate_hero_relations_llm.py --model deepseek-chat --critic-model deepseek-chat

模型逐条标注谁的具体机制对谁的动作形成影响、触发条件、适用边界，并引用原始官方理由。自动检查每批 6 个源 ID、克制方向和逐字证据引文，缺失或不一致不写入。可断点续写。第二模型评审是自动一致性核验，不能代替真实比赛结果的验证。

**本 PR 只提交脚本，未连接用户的 API，也没有执行第二阶段 LLM 标注。**

## 案例

- 廉颇 → 张良：廉颇一、三技能可以干扰张良大招持续施法，免伤用于承担控制威胁。
- 芈月 → 露娜：芈月的大招免疫效果破坏依赖标记的连续施法。
- 盘古 → 百里玄策：缴械打断以普攻为核心的输出窗口。
- 张飞 + 后羿：护盾、击退与控制保护持续输出射手。
- 鬼谷子 + 莱西奥：聚拢敌人让范围输出更容易命中多个目标。

上述案例有官方理由支撑，但没有验证这些组合对当前版本真实胜率的因果效果。

## 尚未写入真实系数

仓库文档报告了营地双排和 91m 对位矩阵的本地统计结果，但这批生成环境在 GitHub 分支只能读到官方关系/能力 CSV，没有可复核的原始 wins、games、patch 切分，因此以下字段保持 null：

- statistical_matchup_win_rate
- statistical_combo_win_rate
- statistical_sample_n
- estimated_effect_pp

未来需要把同版本的对局数、胜场、英雄边际强度、阵营及职业/巅峰赛分段作为数据依据，估计经收缩的克制/协同效应和区间。不要从文本关系直接生成虚假的概率。

## 不改变现网

此次 PR 不触碰选择器、训练策略、RL reward、部署权重及线上 BP 规则。要让自动批注参与决策，必须先完成时间留出、统计校准与行动效果评估。
