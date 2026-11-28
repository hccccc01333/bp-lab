# A06：部署版 v29np selector 能否接入统一基准（可行性报告）

> 结论先行：**不能在当前 checkout 中忠实接入。** A06 必须以
> `status="unavailable"` / `pending_reproduction` 入榜，不能写任何 Top-3 数字。
> 本文件是 A06 的诚实可行性记录，不是"接近可跑"的乐观估计。

## 1. 部署的 selector 究竟是什么

部署系统由**两个独立冻结头**组成（2026-11-18 回退之后，见
`docs/selector_loto_protocol.md` §8、`docs/DEPLOYMENT.md`）：

| 阶段 | checkpoint | 头 | arch | seeds | input_dim | pool_topk |
| --- | --- | --- | --- | --- | ---: | ---: |
| ban | `runs/selector_v29_ens_ban.pt` | 候选间 self-attention | `attn` | 8 | 50 | 15 |
| pick | `runs/selector_v29np_ens_pick.pt` | masked-listwise MLP | `mlp` | 8 | 30 | 15 |

`runs/selector_v31raw_ens_ban.pt`（能力特征，input_dim=58）已在 11-18 回退，
**不是**部署 ban 头，不得用它代替。

真实打分函数是 `src/kplbp/rl/selector_runtime.py` 的
`SelectorAssist.topk(state, k)` → `_rerank(...)`。它先把当前 `DraftState`
变成观测和 base logits（v12 blend），再构造候选池并做 listwise 重排：

- 候选池 = base v12 top-15 ∪ v9 top-15（`pool_topk=15` 写在两个 checkpoint 的
  metadata 里；实测候选数 17–20，不是全 124 英雄）；
- 特征 = base z-score、base 排名倒数、meta/relation/ban-relation、camp log odds、
  分路 onehot、4 个 phase + 2 个 side + pick 标记，加 6 维组成特征；
  **ban 头再加 20 维 player-pool 特征**（30 + 6 + 20 = 50）；
  pick 头无玩家维度（30 + 6 = 30）；
- 合法掩码来自 `DraftState.observe().mask`（等价于 `DecisionTask.legal_mask`）；
  候选池是合法集的子集；
- ban / pick 头各自只处理自己的 phase（`BAN_PHASES=(0,2)`、
  `PICK_PHASES=(1,3)`），不能互换。

历史 reference 路径：`scripts/forward_nov.py::build_eval_context` 是部署 serve
路径的唯一完整装配样例；`scripts/evaluate_selector_v40_tournament.py` 里的
`CONFIGS` 说明 `v29np = wide + composition + no player`；
`docs/agent_v29_wide_pool.md` 与 `reports/selector_v29.md` 给出配置与消融。

### 关键限制：没有忠实的全池 rescore 模式

selector 的输入特征依赖 **base 排名 / z-score / 候选集内 attention**。把
"全部合法英雄"塞进候选表会改变特征分布和 attention 的对比集合，等于换了一个
模型。因此只能声明 `candidate_policy="selector_top15_union"`，不能把 base v12
的全池概率冒充 v29np 的全池分数。`Prediction.meta["base_full_pool_probs"]`
在适配器中明确标为 *base only, not selector scores*。

## 2. 本 checkout 中有哪些资产

存在的（已逐个核对路径）：

- checkpoint：`runs/selector_v29_ens_ban.pt`、`runs/selector_v29np_ens_pick.pt`、
  （另有 `runs/selector_v31raw_ens_ban.pt`，但已回退，不用）；
- base：`runs/agent_kpl_v12_patch/{policy_ppo.pt,policy_seq.pt,policy_seq_s43.pt,
  hero_meta.npz,patch_descriptors.npz}`；
- v9：`runs/bc_seq_v9a42/policy_seq.pt`、`runs/bc_seq_v9a43/policy_seq.pt`；
- 先验：`data/processed/camp_hero_relations_ui.jsonl`、
  `data/processed/91m/meta_prior.npz`、`data/processed/camp_ranked_meta.npz`、
  `data/models/feature_spec_full.json`、`data/processed/heroes.parquet`。

缺失 / 不可用的：

1. **`prematch_games_raw.jsonl` 不存在**（`KPL_SOURCE_ROOT` 未设置，
   `external_source/data/processed/prematch_games_raw.jsonl` 与
   `data/processed/prematch_games_raw.jsonl` 都没有）。它是
   `scripts/train_bc_seq.py::build_player_context` 的输入，用来生成
   `runtime.player_pool` 与队伍阵容。没有它，ban 头的 20 维玩家特征无法构造。
2. 实测复现：把真实 runtime（无 player_pool）与两个真实 checkpoint 加载后，
   pick 头在 phase=1 能打分（`feat=(20,30)`），ban 头在 phase=0 直接
   `RuntimeError: mat1 and mat2 shapes cannot be multiplied (20x30 and 50x48)`。
   这不是权重损坏，而是 20 维玩家特征缺失。
3. `DecisionTask` 没有 player id / team id / `team_ctx` 字段（只有
   `series_id`、`side`、`as_of_date`），即使补齐 raw games，也需要额外的
   task→阵容映射才能复现 serve 路径的玩家特征；凭空填零属于静默替换。
4. checkpoint metadata **没有训练数据口径字段**（检查过全部三个 selector
   checkpoint 的 keys），无法证明其训练语料是否经过英雄重做过滤。因此
   `Prediction.meta["training_validity"] = "unknown"`。

结论：**部署 v29np 的两个头不能同时在统一协议下忠实打分**。只跑 pick 头会
构成静默替换（部署是 ban+pick 混合系统），所以适配器两者都不跑。

## 3. 适配器行为

`research/baselines/v29np.py` 实现 `V29NPPolicy` / `BaselineUnavailable`：

- `fit(train_tasks, val_tasks=None)` 不训练：逐项检查上述资产，缺任何一个就
  `status="unavailable"`，`unavailable_reason` 写出**具体缺失文件/符号**；
  `strict=True` 时同时抛出 `BaselineUnavailable`。
- `predict(task)` 在未就绪时抛 `BaselineUnavailable`，绝不回退到启发式分数。
- 资产齐备（或测试注入 stub）时：按 `task.phase` 选对应头，使用
  `task.state` / `task.legal_mask`，非法候选先剔除再在候选集上归一化；
  `candidate_policy="selector_top15_union"`，`meta` 含
  `historical_candidate_mask`、`rescore_mode`、`candidate_coverage`、
  `base_full_pool_probs`（标注为 base 而非 selector）、
  `training_validity="unknown"`。
- 测试 `tests/test_research_baseline.py` 覆盖：缺资产时的显式失败、严格模式、
  ban 头缺玩家池时的显式失败、stub 打分 respects legal mask、ban/pick 双头分流。

## 4. 历史 35.6% 到底测的是什么

`reports/bo7_blind_oos.md`（2026-11-19）：

- 数据：**8 场 2026-11 BO7 系列赛、44 局、845 个有效决策**，完整全局 BP /
  跨局 Fearless（`blue_used`/`red_used` 逐局累积）；
- 880 手中，Wuce 有 **35 手 `top=[]`**，其中 **1 手同时记录 HTTP 502**，因此未进入
  双方配对；**845 为共同可配对决策，不是非法动作过滤**；
- 我方 = 当前部署 v29np，`forward_nov.py` serve 路径，**unknown-player
  embedding**，候选池为 Top-15 union；对手 = 黑盒无策 D4.0；
- 指标 = **与教练实际 Ban/Pick 动作的一致率**（整体 Top-3 **35.6%**，Top-1
  16.3%，ban 36.7%，pick 34.5%），对比 D4.0 23.6%，差 +12.1pp，
  95% CI [+8.6, +15.6]。**不是胜率，不是全池 Top-3，不是"打败教练"**；
- 该 35.6% 是**受限候选池内的 Top-3**：先由 Top-15 union 限定候选，再看教练
  动作是否落在重排前三。它和统一协议的 `full_legal_pool` Top-3 不可比；
- 时间口径：评估局（2026-11）在 selector 的 OOS 边界（2026-10-27）之后，但
  selector 与其 base v9/v12 **训练于更早的未过滤语料**
  （`reports/selector_v29.md`：ban/pick 头训练窗口约 2,300 个 Aug 决策；base
  到 10-27）。按当前实验室默认 `validity="rework_tier_b"` 看，这批权重可能
  继承了 stale-hero 污染；checkpoint 无 provenance，无法证实或排除。
  另外 `heroes.parquet` 的 meta 率是 full-corpus口径，存在 as-of 泄漏
  （`research/datasets/validity.py::audit_validity` 的 `meta_rate_asof_leak=True`）。

## 5. A06 的状态判定

### 必须是 `pending_reproduction`（当前状态）若任一条件成立

1. 适配器 `status="unavailable"`（本 checkout 即如此），或两个头不能同时按
   部署配置打分；
2. checkpoint 的训练数据 validity 无法证明等于基准口径；本 checkpoint 为
   `"unknown"`，而实验室默认 `rework_tier_b`（
   `data/processed/hero_reworks/games_valid_tier_b.parquet`，2,450 局）；
3. 候选池不能逐决策复现 v12 top-15 ∪ v9 top-15，或缺少 per-decision
   `candidate_coverage`；
4. 只报受限池 Top-3 而不报全池覆盖率/指标，或把 base 全池概率当 selector 分数；
5. 用 845 手盲测数字替代统一协议（test=2026-10 / forward=2026-11）的新跑分。

### 只有全部满足才可标 `verified`

1. 两个真实 checkpoint（ban `v29_ens_ban.pt` / pick `v29np_ens_pick.pt`）按
   arch=`attn`/`mlp`、input_dim=50/30、`pool_topk=15`、8-seed 集成加载，
   且 runtime 与 `forward_nov.py::build_eval_context` 特征完全一致；
2. player-pool raw games 与 task→阵容/比赛日期映射齐备，serve 路径可用相同
   as-of 信息重放（不得用零向量冒充玩家特征）；
3. 逐决策候选池精确复现 Top-15 union，报告 `candidate_coverage` 与受限池 /
   全池两套指标；按系列赛 bootstrap；
4. checkpoint 训练语料的 validity 可证明 == `rework_tier_b`（或明确登记为
   `unfiltered` 敏感性对照）；任务集也用同一 validity 与 >=2 天 snapshot lag；
5. 在统一协议上独立重跑，并在 845 手 OOS 集上复现 35.6%（允许由采样误差
   解释的偏差），且明确写出它与全池指标的不可比性。

当前满足 0–2 项中的部分（checkpoint 在，但资产/口径证据不全），因此
**A06 = `pending_reproduction`，无分数**。

## 6. 集成者需要在 leaderboard 写什么

```text
A06 | v29np (deployed selector adapter) | status=unavailable | verdict=pending_reproduction
    | top3=-- | candidate_policy=selector_top15_union | candidate_coverage=--
    | training_validity=unknown
    | reason=missing prematch_games_raw.jsonl -> ban head needs 20 player-pool
             columns (input_dim=50); pick head alone is not the deployed system
```

不要把 `reports/bo7_blind_oos.md` 的 35.6% 直接抄进 leaderboard 的 A06 行：
它是 2026-11 的受限池盲测历史证据，可以放在备注/证据列，但必须带
"845 hands / 8 BO7 / Top-15 union / unknown training validity" 限定词。
