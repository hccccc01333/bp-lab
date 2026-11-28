# V5 规则迁移到 V29 pick 头：负结果（无显著增益）

> 项目需求"试 V29 版本"。V29 是实际部署的 selector（v29 ban + v29np pick 混合系统）。
> 本报告是 **pick-only 迁移测试**，不是部署复现。EXPLORATORY，无质量声称，负结果如实记录。

## 为什么只能测 pick 头（诚实边界）

- V29 部署是 ban+pick 混合系统。`docs/RESEARCH_LAB_V1_V29NP.md` §2 明确裁决：
  缺 `prematch_games_raw.jsonl`（本机确实没有），ban 头 20 维 player 特征无法构造，
  只跑 pick 头构成"静默替换"，故官方适配器两者都不跑。
- 但我的目标不是复现部署，而是"规则先验能否迁移到另一个更强 backbone"。
  这是**受限迁移实验**：只用 v29np pick 头（drop_player，input_dim=30），
  空 player context 按协议 §4.3 对 pick 头等价（`fit()` 真实 ready，非 stub）。
  ban 头不碰、不冒充完整 v29np。
- V29 是 restricted-pool（top15∪top15，约22候选）ranker，规则在候选池内 rerank：
  `score' = log(prob) + μ·rule`，非 full-logit 注入。

## 结果（819 pick 手，训练赛 draft-18）

| 配置 | pick Top-3 |
|---|---|
| V29 pick 头（原始） | 0.304 |
| V29 + v0 规则 | 0.304 |
| V29 + v2 规则 | 0.298 |

- **v2 − raw = −0.0062，bootstrap CI [−0.0167, +0.0043]**——跨 0，**无显著增益也无显著伤害**。

## 对比与解读

| backbone | v2 规则效果 |
|---|---|
| A05（弱，pick1 0.455） | 盲测 +0.0155 CI[+0.0079,+0.0231] 稳健 |
| V29 pick 头（强，pick 0.304 但 retrained differently） | −0.006 CI[−0.017,+0.004] 无增益 |

**这个负结果划定了规则的适用边界**：规则先验帮的是 A05 这种没学到条件式博弈逻辑的弱 backbone；
V29 pick 头是另一个训练体系（listwise、restricted pool、已很强），规则 bump 在里面是噪声——
甚至轻微负向。这跟 V5 核心问题的答案一致：**规则提供的是"A05 尚未学到的增量"；
对已经学到（或以不同方式学到）的模型，没有增量**。

这不推翻 V5 结论——V5 从一开始就锁定 A05 为 frozen backbone，规则是为它设计的。
它只是说明"规则不能无差别迁移到任意模型"。

## 次要局限

- pick-only（ban 头因 player 资产缺失不可用），所以 v2 里 ban2 拆组合规则完全没测到；
- restricted pool 内 rerank，规则调整空间被 base model 的候选筛选压缩；
- 空 player context 只对 pick 头证明等价（协议 §4.3），未对 ban 头验证（故不用）。

## 结论

V29 pick 头迁移测试：**无显著增益（点估计微负、CI 跨 0）**。诚实记为负结果。
规则先验是 A05-conditional 的，不可无差别迁移。这与预注册的核心问题表述自洽：
增量是相对特定 frozen backbone 的。要真正普适，需要把规则内化进训练（蒸馏那条线只成功 1/4）。
