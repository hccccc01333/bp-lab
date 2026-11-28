# BP Research Lab V1 — 首批实验结果（A01–A06）

> 口径：真实清洗语料 `rework_tier_b`，`kpl_global_bp`，时间切分 test=2026-10，
> `full_legal_pool`，seed=42，逐手预测按 `series_id` 聚类 bootstrap（39 个聚类）。
> 每臂 `--sample 160`：train / val / test 各 160 手。**这是管线级烟测规模，不是最终科学结论。**

## 1. 排行榜（数据与结果分列）

| 模型 | Top-3 | 相对 A01 的配对差 [95% CI] | 候选覆盖率 | 判定 |
| --- | ---: | --- | ---: | --- |
| A01 Frequency / Markov | 0.1250 | — (基线，vs uniform +0.0382 [-0.0207, +0.1026]) | 1.000 | no_gain |
| A02 LightGBM Ranking | **0.2437** | **+0.1300 [+0.0506, +0.2257]** | 1.000 | supports_improvement |
| A03 Hero Embedding + Linear | 0.1313 | +0.0050 [-0.0499, +0.0538] | 1.000 | no_gain |
| A04 Two-Tower | 0.0938 | -0.0341 [-0.0955, +0.0278] | 1.000 | no_gain |
| A05 Transformer | 0.0750 | -0.0440 [-0.1144, +0.0390] | 1.000 | no_gain |
| A06 v29np（部署对照组） | — | — | — | unavailable / pending_reproduction |

完整数据清单与机器可读记录见 [leaderboard.md](../reports/research_lab/leaderboard.md)、
[comparison.md](../reports/research_lab/comparison.md) 与
`reports/research_lab/BP-A-REC-*/`（每实验 5 个归档文件）。

**唯一有正向证据的是 A02**：在传统特征 + LightGBM 排序下，相对 A01 的 Top-3 提升
13.0pp，系列聚类 CI 不跨 0。A03–A05 在本次小规模样本下都没有稳定收益；
A05 的点估计甚至低于 A01，但 CI 跨 0，只能记为 `no_gain`，不能记为“有害”。
所有实验都带 `meta_rate_asof_leak=True` 警示，因此 A02 也不能升级为“已验证胜利”。

## 2. 英雄重做 / 版本漂移的实测影响

有效性门禁默认使用 `rework_tier_b`：9,857 局中丢弃 7,407 局（75%），
保留 2,450 局（2,246 train / 39 val / 165 test），test 分过期英雄率为 **0**。

A01 做了一个专门的敏感性实验：**算法、超参、种子与评测的 160 手 test 完全相同，
只改变训练语料**（tier_b 清洗 vs unfiltered 未清洗），重新拟合后对比：

| 训练语料 | Top-3（同一 test 分） |
| --- | ---: |
| `rework_tier_b`（默认） | 0.1250 |
| `unfiltered`（仅敏感性） | 0.18125 |
| 差值 | **+0.0562** |

即：在被重做英雄污染的早期决策上训练，会让同一批 2026-10 干净测试决策的
Top-3 虚高约 5.6pp。这直接验证了“研究结论可能建立在未清洗数据上”的担忧。
注意这是单臂、160 手规模的指示性结果，尚未做多种子 / 跨赛事复验，
不能当作精确的污染效应估计；但它足以说明 V1 默认清洗语料、并把 unfiltered
降级为敏感性对照是必要的。

## 3. A06：部署对照组无法忠实接入

- 缺失 `prematch_games_raw.jsonl`（`KPL_SOURCE_ROOT` 未设置）→ ban 头
  `selector_v29_ens_ban.pt`（input_dim=50）缺少 20 维玩家池特征，实测
  `mat1/mat2 (20x30 vs 50x48)`。
- pick 头虽可单独打分，但只跑 pick 属于静默替换，适配器拒绝这样做。
- checkpoint 无训练数据有效性元数据 → `training_validity=unknown`。
- 历史 845 手 / 35.6% 是 Top-15 union 受限候选池内、8 场 BO7 的结果，
  与 `full_legal_pool` 不可比，且选择器训练于过滤前语料。

因此 A06 记为 `pending_reproduction`，排行榜写 `—`，不写 0，也不抄 35.6%。
详见 [RESEARCH_LAB_V1_V29NP.md](RESEARCH_LAB_V1_V29NP.md)。

## 4. 首批验收标准核对

| 标准 | 状态 |
| --- | --- |
| 每个实验可复现（配置、种子、版本、5 文件归档） | 达成 |
| 所有模型评价口径一致（任务/切分/规则集/候选池/指标） | 达成 |
| 算法优劣有明确证据（配对差 + 聚类 CI + 符号检验） | 达成（A02 正向；其余无稳定收益） |
| 所有失败都有记录（A06 不可用、无效实验判定、警示与 caveat） | 达成 |
| “至少有一个新模型击败 v29np” | **不是验收标准，也未声称** |

## 5. 已知局限与下一步

- 样本规模小（每臂 160 手）；需要提高 train 预算并在多个种子上重跑，
  再用保留的 2026-11 语料做最终盲测。
- `heroes.parquet` 的 meta 率是全历史口径，所有方法共享 as-of 泄漏；
  V2 需按赛场版本构造滞后特征。
- A01–A05 中 A01/A03/A04/A05 是研究代理模型，不是任何专有的部署模型复现；
  A02 是忠实的小型 LightGBM 排序器实现。
- 图学习、搜索、离线 RL、LLM/Agent 尚未进入本轮；应在 A01–A06 口径稳定后
  按研究计划逐轮加入。

研究成果库已有 6 条带重开条件的记录，可用
`python -m research.cli findings --query "rework"` 查询。
