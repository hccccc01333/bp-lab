# 预注册：S12 — 系列赛内位置与对手前序信息（结果前写定，轮 6）

> BP 是 20 手 × BO3/5/7 的多轮博弈。全局 BP 只强制"已用英雄不可再用"，
> 但教练是否还会根据**系列赛位置**和**对手前几局的英雄使用**系统性调整？
> 本轴直接检验这两类信息是否携带超出当前局状态的预测信号。

## 1. 新算法（文件 `src/kplbp/bench/algo_series_adapt.py`）

- `game_index_prior`：按 `game_index`（1/2/3/4/5+）分桶的条件频率，平滑到近期窗口先验；
  只用当前局之前的历史对局，不含本系列赛未来局。
- `opp_adapt_prior`：在 `recent_window_prior` 基础上，用**本系列赛前几局对手的 pick 集合**
  做两类调整：ban 端提高对手高频英雄权重，pick 端用仓库 counterfactual/pair 关系表
  给出反制英雄权重（若表不可用则退化为对位频率）。必须是确定性、CPU、<50ms/决策。
- 两者 `surrogate=True`，caveats 明确"MECHANISM TEST ONLY: descriptive conditional frequency, no win model"。

## 2. 设置与判据

- 评测：2026-11 真实逐手 forward 880 决策 × 4 seed（与 `reports/bench_forward/` 同协议）；
- 对照：`uniform_legal`, `meta_prior`, `recent_window_prior`；
- n-boot=5000，按系列赛聚类；输出 `reports/bench_series_adapt/`。

**H1（位置信息）**：`game_index_prior` vs `recent_window_prior` 的 ΔTop-3 CI 下界 > 0。
**H2（对手前序信息）**：`opp_adapt_prior` vs `recent_window_prior` 的 ΔTop-3 CI 下界 > 0。
**H3（冠军不被超越）**：任何算法相对 `recent_window_prior` 的 ΔTop-3 CI 上界 ≤ 0。
**H4（描述性）**：统计 Coach 动作在 game_index=1 vs ≥2 的分布 JS 散度，仅报告方向，不做显著性。

## 3. 边界

- 44 局 / 8 系列赛 / 单赛事；可能收益很小；代理频率，不是胜率或决策质量。
