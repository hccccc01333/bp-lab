# 预注册：P1 首批横评（2026-11-20，结果前写定）

> 对 `docs/survey_2021_2026/README.md` 的 P1 短名单做第一批实现后的横评。
> 新增 10 个算法：`listnet_hero_id`, `masked_bc`, `behavior_transformer`,
> `rm_plus_reduced`, `cfr_plus_reduced`, `dcfr_reduced`, `qre_logit`,
> `pimc_determinization`, `gumbel_mcts_lite`, `one_step_rosmo`。
> 运行前写定；开跑后不得改判据。

---

## 1. 问题与切分

- split = test（2026-10），sample = 300 决策/seed，seeds = 42/43，共 600 决策；
- 对照基线固定为 P0 的 `recent_window_prior`（当前最强）与 `meta_prior`；
- 91m 快照滞后 ≥2 天，与 P0 一致；forward 仍为空，记 N/A。

选择 300/seed 而非全量是**算力约束**（本机同时有其他重型任务）：
4c/8t、约 2GB 可用内存、P1 单决策 0.02–1s；本批是筛选，不是终局结论。

---

## 2. 假设与判据

**H1（受控对照，listwise vs pointwise）**：`listnet_hero_id` 的 Top-3 高于
`masked_bc`（两者共享特征/数据/架构，唯一差异是 loss）。
- 判据：ΔTop-3 > 0 且按系列赛聚类 bootstrap 95% CI 下界 > 0。
- 次级：ΔNLL 方向单独报告，不并入 H1 判定（两者可能一个更准排序、一个更准概率）。

**H2（搜索机制）**：`pimc_determinization` / `gumbel_mcts_lite` / `one_step_rosmo`
在 NLL 上不劣于 `meta_prior`（ΔNLL ≤ 0 且 CI 上界 ≤ 0）。
- **预期失败**：proxy value 已公开声明不可信（`src/kplbp/search/proxy_value.py` 的文件头），
  Gumbel 烟测中 32 sims 与同预算贪心持平；本假设是**可证伪的机制检验**。
- 无论结果，均不得写成"搜索提升 BP"，只能写"在透明代理输入下的机制表现"。

**H3（均衡/后悔）**：`rm_plus_reduced` / `cfr_plus_reduced` / `dcfr_reduced` / `qre_logit`
的 Top-3 不优于 `recent_window_prior`。
- 若优：先检查 reduced game 的 meta-rate proxy 是否与频率先验同源；同源则判为信息冗余，不算增益。
- 必须同时报告 `task.meta` 中的 exploitability / best-response gain，不能只报一致率。

**H4（守护）**：`recent_window_prior` 仍为本批最强基线（Top-3 与 NLL 双第一）。
- 若某 P1 算法在两项上都显著超过它，标记 `PROMISING`，进入全量 + 多 seed 复验；
- 否则按 kill criteria 关闭该线在当前代理输入下的投入。

---

## 3. 指标与统计

同 P0：Top-1/3/5、NLL、Brier、ECE、熵、非法率、延迟；按 phase/game_index/bo/side 分层；
配对差用系列赛聚类 bootstrap（B=5000，seed=20261120），4 seed 不适用（本批 2 seed，报告 mean±sd）。

---

## 4. Kill criteria

1. 相对 `recent_window_prior`，NLL 与 Top-3 同时为负且 CI 跨 0 → 该算法线在当前输入下 NO-GO；
2. 只在代理指标（V_AUDIT / exploitability）为正而主指标为负 → 记为"代理增益，未验证"；
3. 非法动作 > 0 或归一化误差 > 1e-8 → 该算法 FAIL 并剔除；
4. 搜索类若 8/32/128 sims 无单调/有意义差异 → 记录"sim 预算不敏感"，停止调 sims。

---

## 5. 输出

```
reports/bench_p1/<timestamp>/{manifest.json,...csv}
reports/bench_p1/paired.json
reports/bench_p1/CONCLUSION.md   # 逐假设 PASS / FAIL / 无证据
```
