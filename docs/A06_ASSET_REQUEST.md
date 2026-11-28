# A06（v29np 部署对照组）素材请求清单

A06 目前是 `unavailable / pending_reproduction`，排行榜写 `—`。
要让部署版 v29np 在统一协议下可复现，需要确认以下三样东西。
这不是"最好有"，而是缺一不可——只跑 pick 头属于静默替换，不会得到 A06 分数。

## 1. `prematch_games_raw.jsonl`（ban 头必需）

- 部署 ban 头 `runs/selector_v29_ens_ban.pt` 是 `attn` 架构、`input_dim=50`、
  8 seeds、`pool_topk=15`，其中 **20 维来自玩家池特征**。
- 这些特征由 `scripts/train_bc_seq.py::build_player_context` 从
  `prematch_games_raw.jsonl` 构造。该文件在本 checkout 中不存在
  （`KPL_SOURCE_ROOT` 未设置；`external_source/data/processed/` 与
  `data/processed/` 下都没有）。
- 实测结果：pick 头可打分（`feat=(20,30)`），ban 头直接报
  `mat1/mat2 shapes cannot be multiplied (20x30 and 50x48)`。
- 请提供文件路径或设置 `KPL_SOURCE_ROOT` 指向包含该文件的目录。
  只要 KPL 赛场原始阵容数据可用，且 serve 路径与
  `scripts/forward_nov.py::build_eval_context` 一致，这一步就能解。

## 2. 决策 → 队伍/选手阵容的映射

- 当前 `DecisionTask` 只有 `series_id`、`side`、`as_of_date` 等字段，
  没有 player id / team id / `team_ctx`。
- 即使补齐原始 archive，也需要按决策的比赛与日期重建当时的双方阵容，
  才能生成与部署 serve 路径相同的玩家池特征。凭空填零属于静默替换。
- 可以提供：(a) 带 battle_id/系列的阵容映射表；或 (b) 允许我扩展
  `DecisionTask` 增加 `team_ctx` 字段的明确授权，并说明来源口径。

## 3. checkpoint 训练语料有效性证明

- 三个 selector checkpoint 的 metadata 中**没有训练数据口径字段**，
  因此 `Prediction.meta["training_validity"] = "unknown"`。
- 实验室默认语料是 `rework_tier_b`（2,450 局）。按该口径，
  未过滤语料训练出的权重可能继承了 stale-hero 污染。
- 请提供训练时窗与数据文件（或明确声明它是 `unfiltered` 敏感性对照）。
  否则即使技术接入成功，也只能记为 `pending_reproduction`。

## 恢复流程

满足以上三项后：

1. 适配器 `V29NPPolicy.fit()` 的资产检查应全部通过；
2. 用 `forward_nov.py::build_eval_context` 的同一特征装配逐决策重放；
3. 报告逐决策 `candidate_coverage` 与 Top-15 union 受限池 / 全池两套指标
   （受限池 35.6% 不能当全池分数）；
4. 按系列赛 bootstrap，并在统一协议（cleaned validity + ≥2 天 snapshot lag）
   上独立重跑，才可把 A06 从 `pending_reproduction` 改为 `verified`。

完整论证见 [RESEARCH_LAB_V1_V29NP.md](RESEARCH_LAB_V1_V29NP.md)。
