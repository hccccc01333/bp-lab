# P3 对手建模族：实现与机制验证（bench）

> 本文件只描述**测量工具**与**机制测试**，不宣称任何胜率收益或对手信号被发现。
> 预注册见 `docs/prereg_p3_combinatorial_opponent.md`；负面背景见
> `reports/research_conclusions_202611.md`（教练指纹 Jaccard 0.12、门控 AUC 0.53–0.58、
> 最佳单局胜负信号 AUC≈0.61）与综述 `docs/survey_2021_2026/02_marl.md`。

## 1. 交付物与注册

| 项 | 内容 |
|---|---|
| 代码 | `src/kplbp/bench/algo_opponent.py`（唯一新增代码文件） |
| 文档 | 本文件 `docs/bench_p3_opponent.md` |
| 写入范围 | 仅上述两个文件；未修改 runner、algorithms.py 或任何既有文件 |

两个 scorer 均通过 `@register(...)` 注册，签名 `(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray`：

| 名字 | surrogate | `reused_asset` |
|---|---|---|
| `dron_opponent_embed` | `True` | `ctx.builder.games`（train-only，as_of−2d 滞后）经 `TaskBuilder` 重建 |
| `psro_lite_br` | `True` | `ctx.builder.games`（train-only，as_of−2d 滞后）+ `ctx.proxy_game_win` 代数 |

两者的 `caveats` 均以 **"MECHANISM TEST ONLY: proxy payoff, opponent types not identifiable (Jaccard 0.12, gate AUC 0.53-0.58)"** 开头，且明确写明"不宣称胜率收益"。

**集成注意**：本模块在 import 时注册。既有 runner 显式列出可选算法模块，而该 runner 不在此任务写入范围内；要让 `registry()` / `run_algorithm` 看到这两个 scorer，需在 runner（或 `kplbp.bench.algorithms`）增加一行：

```python
import kplbp.bench.algo_opponent  # noqa: F401  -- registers P3 opponent scorers
```

下列验证脚本显式 import 了本模块，因此不依赖该改动。

## 2. 对手类型构造（`dron_opponent_embed`）

1. **历史来源**：`ctx.builder.games` 中日期 `< cutoff` 的对局；`cutoff = min(ctx.train_cutoff, as_of_date − snapshot_lag_days, "2026-09-01")`，`snapshot_lag_days >= 2`。
2. **co-occurrence 向量**：每个 `team_id` 一行，跨其对局累加该队 picks（权重 1.0）与 bans（权重 0.35），再作 L2 归一化 —— 即"队伍/阵容英雄共现向量"。真实语料得到 **79 支队伍 × 133 英雄**。
3. **确定性 PCA**：对中心化矩阵做 `np.linalg.svd`，每根主轴用"最大绝对值分量为正"固定符号，取前 `PCA_DIM=16` 个轴。
4. **确定性 k-means**：在 PCA 嵌入上做 k-means++（`np.random.default_rng(seed ^ 0xD20A)`）、25 次迭代、空簇用最远点重置。`K ∈ {2,4,8}`，默认 **4**（`ctx.p3_dron_k` 覆盖）。
5. **类型推断**：当前决策中对手（另一侧的 `state.picks`/`state.bans`）的**部分**阵容向量 → 同一 PCA 基 → 与 K 个质心的余弦相似度 → 温度 `TYPE_TAU=0.1` 的 softmax 软后验 `q`（并记录 `task.meta["p3_dron_type"] = argmax q`）。
6. **条件频率策略**：训练决策用同一 builder 重建（限制 ≤500 场、整场保留 fearless 顺序），对每条训练决策用同样的部分对手向量求 `q`，以 `q` 为权重累加 `counts[k, phase, side, game_bucket, hero]`；推理时 `counts_cond = einsum("k,kpsgh->psgh", q, counts)`，加 `alpha=25` 的 meta 先验平滑，最后过 `legal_probs`。
7. 质心只可**置换辨识**；`q` 是软后验，不是观测到的教练身份。

实测 K=4 的簇大小为 `[37, 19, 7, 16]`（K=2: `[44,35]`；K=8: `[18,13,7,2,9,16,11,3]`，已有 2 人小簇，无稳定性含义）。

## 3. 经验对手混合与一步最佳响应（`psro_lite_br`）

- **混合**：从同一 train-only 语料直接按日志顺序统计 `P(对手下一手 | phase, side, game_bucket, progress)`，`progress` 为该侧已产生的 pick/ban 数（0–5 桶），加 `alpha=5` 的 meta 先验并按当前 `legal_mask` 重归一化。**不做在线 self-play，不求 PSRO/均衡。** 这是边际条件频率，不是学到的对手策略。
- **收益**：`ctx.proxy_game_win` 的同一代数：`p_blue = sigmoid(3*(strength_blue - strength_red) + 0.08*(s_blue - s_red))`，`strength` = 阵容 `meta_pick_rate` 均值，空阵容取 0.35；转成我方效用 `u = 2*p(我胜) - 1`。
- **pick**：对每个合法候选 `h`，`payoff[h] = Σ_a q[a] · u(own+h, opp+a)`（n_legal × n_legal 矩阵乘，实测 brute-force 约 **0.16 ms**）。
- **ban**：把 ban 视为剥夺：`payoff[h] = q[h] · (E[u | a≠h] - u[h])`，即对手原会拿 h 时被迫转向剩余混合造成的我方效用变化。
- **输出**：`scores = 6.0 * payoff + 0.30 * log(meta prior)`，再 `legal_probs`；保证非法英雄恰为 0、合法全为正且和为 1。`task.meta` 记录 payoff 类型、brute ms、best hero、cutoff、fit 秒数等。

## 4. 泄漏纪律

- 所有拟合资产（队伍共现矩阵、PCA 基、质心、类型条件计数、对手混合）只用 `date_str < cutoff` 的对局；同日与截止日后一律排除。
- cutoff 参与缓存键；更早 as-of 的决策触发更严格重拟合。实测：
  - `as_of=2026-10-03, train_cutoff=2026-09-01 → cutoff=2026-09-01`（eligible 8,706 场）；
  - `as_of=2026-03-01 → cutoff=2026-02-27`（恰为 as_of−2d，仍严格 `<`，因此实际最多用到 2026-02-26）。
- 拟合状态挂在 `ctx` 上，不写任何模型文件。

## 5. 真实 test-split 验证（`split=test`, `sample=300`, `seed=42`, `bo=0`, `ban_count=0`, 157 ban + 143 pick）

| 检查项 | `dron_opponent_embed` | `psro_lite_br` |
|---|---|---|
| 输出 shape == `n_heroes` | 300/300 通过 | 300/300 通过 |
| 非法英雄质量 > 1e-12 | 0 次 | 0 次 |
| 合法质量误差 > 1e-8 | 0 次 | 0 次 |
| 合法英雄非正质量 | 0 次 | 0 次 |
| 冷启动（含拟合）首手 | 6,420 ms（其中 fit 5.94 s） | 1,662 ms（其中 fit 1.65 s） |
| 热推理 mean / p50 / p95 / max | 1.25 / 0.61 / 3.12 / 39.3 ms | 0.88 / 0.84 / 1.80 / 3.29 ms |
| 重复 ctx 300 手最大绝对差 | **0.0**（300/300 bit-identical） | **0.0**（300/300 bit-identical） |
| `K ∈ {2,4,8}` 契约 | 各 60/60 通过 | — |

热推理远低于 prereg 的 **≤50 ms/decision**；冷拟合在 prereg 的 ≤3 min/fit 预算内。DRON 的单次 39 ms 最大值是进程 GC 抖动，不是常态（p95 为 3.1 ms）。

仅作描述的 top-3 命中率点估计（**不是显著性检验、不是收益宣称**）：`dron_opponent_embed` 0.147、`psro_lite_br` 0.093；同 300 手参考基线 `uniform_legal` 0.060、`meta_prior` 0.120、`recent_window_prior` 0.280。点估计低于简单近期窗口基线，方向与 H2/H3 的"无可用对手信号"预期一致；本任务未运行按比赛聚类的 bootstrap，因此**没有**判定显著性。

## 6. 结果不能证明什么（明确边界）

1. **不能证明任何胜率或 BP 质量收益。** 所有指标只是与"从最终 picks/bans 集合重建的顺序"中的教练动作的一致率；该标签不是带时间戳的真实人类动作，且离线一致率 ≠ 对局胜率。
2. **不能证明对手类型可辨识。** 注册 caveat 明写 Jaccard 0.12、门控 AUC 0.53–0.58；K 个质心仅在置换意义下确定，软后验 `q` 由部分阵容推断，不等于队伍/教练身份。K=8 出现 2 人簇，说明细分没有数据支撑。
3. **不能证明代理收益可信。** payoff 是 meta 胜率代理 `proxy_game_win`（最佳单局 AUC≈0.61，价值/搜索轨道 NO-GO），不是训练出的价值模型；没有 OPE、没有 rollout、没有真实胜负反馈。
4. **不能证明这是 PSRO/DRON 的"正统"复现。** 没有在线 self-play、没有元策略求解、没有 RNN 辅助监督；psro_lite 只是对经验边际混合的单步穷举最佳响应，dron 只是 PCA+k-means+条件频率。它们是**机制测试用的轻量替身**。
5. **不能外推统计结论。** 验证为单 seed、n=300 的契约/时延检查；未做两 seed 同向、聚类 bootstrap 或全量复验（H4 的统计部分不在本任务范围）。
6. 本模块尚未出现在 runner 的默认 `registry()` 中（见 §1 集成注意），因此这些数字不来自官方 bench 报告。
