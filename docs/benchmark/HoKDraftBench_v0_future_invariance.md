# HoKDraftBench v0 — Future-Data Invariance Audit (internal)
# HoKDraftBench v0 — 未来数据不变性审计(内部)

> 状态 / Status: 仪器自检,**不是计分任务**。
> 生成时间 / Generated: 2026-11-28T11:17:52.540976+00:00。

## 口径 / Method

- 查询决策:8 个,as_of = `2026-10-02`。
- 两个语料仅差在 as_of 之后追加的 12 局合成对局,且这些对局强烈偏好少数英雄。
- 对每个算法比较同一决策在两语料下的概率向量;max |Δp| > 1e-9 记为泄漏标记。

## 结果 / Results

标记数 / flagged: **0 / 37**

| algorithm | max Δp | mean Δp | leak? |
|---|---:|---:|---|
| `behavior_transformer` | 0.000e+00 | 0.000e+00 | no |
| `blind_g7_batch` | 0.000e+00 | 0.000e+00 | no |
| `btl_hero_strength` | 0.000e+00 | 0.000e+00 | no |
| `btl_lineup` | 0.000e+00 | 0.000e+00 | no |
| `btl_one_step` | 0.000e+00 | 0.000e+00 | no |
| `bwk_primal_dual` | 0.000e+00 | 0.000e+00 | no |
| `cfr_plus_reduced` | 0.000e+00 | 0.000e+00 | no |
| `coach_imitation_surrogate` | 0.000e+00 | 0.000e+00 | no |
| `cpsat_lineup` | 0.000e+00 | 0.000e+00 | no |
| `dcfr_reduced` | 0.000e+00 | 0.000e+00 | no |
| `discrete_cql` | 0.000e+00 | 0.000e+00 | no |
| `discrete_iql` | 0.000e+00 | 0.000e+00 | no |
| `dron_opponent_embed` | 0.000e+00 | 0.000e+00 | no |
| `game_index_prior` | 0.000e+00 | 0.000e+00 | no |
| `gumbel_mcts_lite` | 0.000e+00 | 0.000e+00 | no |
| `ilp_lineup` | 0.000e+00 | 0.000e+00 | no |
| `lazy_submodular_greedy` | 0.000e+00 | 0.000e+00 | no |
| `listnet_hero_id` | 0.000e+00 | 0.000e+00 | no |
| `masked_bc` | 0.000e+00 | 0.000e+00 | no |
| `masked_ppo` | 0.000e+00 | 0.000e+00 | no |
| `masked_ppo_bc_warm` | 0.000e+00 | 0.000e+00 | no |
| `meta_prior` | 0.000e+00 | 0.000e+00 | no |
| `meta_prior_lagged_91m` | 0.000e+00 | 0.000e+00 | no |
| `one_step_rosmo` | 0.000e+00 | 0.000e+00 | no |
| `opp_adapt_prior` | 0.000e+00 | 0.000e+00 | no |
| `pimc_determinization` | 0.000e+00 | 0.000e+00 | no |
| `psro_lite_br` | 0.000e+00 | 0.000e+00 | no |
| `qre_logit` | 0.000e+00 | 0.000e+00 | no |
| `recent_window_prior` | 0.000e+00 | 0.000e+00 | no |
| `rm_plus_reduced` | 0.000e+00 | 0.000e+00 | no |
| `seq_opponent_gru` | 0.000e+00 | 0.000e+00 | no |
| `series_dp_full` | 0.000e+00 | 0.000e+00 | no |
| `series_dp_marginal` | 0.000e+00 | 0.000e+00 | no |
| `td3_bc_discrete` | 0.000e+00 | 0.000e+00 | no |
| `team_conditional_prior` | 0.000e+00 | 0.000e+00 | no |
| `team_conditional_recent` | 0.000e+00 | 0.000e+00 | no |
| `uniform_legal` | 0.000e+00 | 0.000e+00 | no |

## 边界 / Boundaries

- 不变性通过只说明该算法在此构造下未读未来局;不等于训练/部署无偏。
- `ctx.table` 是全量英雄表,若某算法直接读全量 pick/ban rate 则对两语料天然不变,
  但那属于“静态全量先验穿越”(协议 §6 全局统计穿越),需与 as-of 纪律分开判断。

协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。
