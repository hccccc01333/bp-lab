# BTL 英雄强度价值输入：实现与实测记录

预注册：`docs/prereg_btl_value_input.md`。本文件只记录**新文件**
`src/kplbp/bench/algo_btl.py` 的拟合规范、系数归一化、契约/耗时实测与不可证明的边界。
未修改任何既有文件；runner 需自行添加 `import kplbp.bench.algo_btl  # noqa: F401`
才会注册下面三个算法。工作树中的未提交改动未被触碰。

---

## 1. 拟合规范（唯一一次 / 每个 AlgorithmContext）

### 1.1 数据与截止时间

- 数据源：`ctx.builder.games`（forward 实测为 `data/processed/games_with_nov.parquet`；
  截止日之前与 `data/processed/games.parquet` 内容相同，多出的 44 局均为 2026-11）。
- 严格无泄漏：`date_str[:10] < cutoff`，其中
  `cutoff = min(ctx.train_cutoff[:10], as_of_date[:10] - 2 天)`。
  实测 `train_cutoff = 2026-09-01`、`as_of = 2026-11-01/…/11-08`，故 **cutoff = 2026-09-01**。
- 行按 `date_str, match_id, game_no, game_index` 稳定排序；`team1_win` 非空、
  `picks_blue`/`picks_red` 各恰好 5 人、`team1_id != team2_id` 才入样。
- 结果按 `(cutoff, hero_ids)` 缓存在 `ctx._btl_fit_cache`；标准 forward 配置下每个 ctx
  恰好拟合一次（`n_fits = 1`，4 个 seed 均如此）。

### 1.2 模型（稀疏设计矩阵，一次 L-BFGS）

```
logit P(team1 胜) = (θ_team1 − θ_team2)
                  + Σ_h β_h·[h ∈ team1 picks] − Σ_h β_h·[h ∈ team2 picks]
                  + γ·side + intercept
```

- `side = +1` 当 team1 是蓝方，`−1` 当 team1 是红方（取自 `blue_is_team1`）。
- `team1 picks = picks_blue` 若 team1 为蓝，否则 `picks_red`；team2 取另一列。
- 设计矩阵列顺序：`[team dummies … | hero dummies … | side | intercept]`，
  每行 team1 的队伍/英雄取 `+1`、team2 取 `−1`，side 列 `±1`，intercept 列恒 `1`。
- 队伍效应 θ 与英雄效应 β **联合估计**，避免把强队的稳定选用误当成强英雄。

### 1.3 正则与优化器（精确可复现）

- 目标函数（sklearn `LogisticRegression`）：
  `min_w 0.5·||w||² + C·Σ_i s_i·log(1+exp(−y_i·x_i·w))`, `C = 1.0`，
  即 `fit_intercept=False` 且 intercept 作为显式列，L2 对所有系数一致。
- 时间半衰期样本权重 `s_i = 0.5 ** (age_days_i / 120)`，`age_days` 从 cutoff 日起算；
  因此权重 ∈ (0,1]，近期局权重更大。
- `solver="lbfgs"`, `max_iter=500`, `tol=1e-8`, `random_state=0`，CPU、无 RNG。
  同一个 ctx、不同 ctx、不同 seed 的 β 逐元素差为 `0.0`。

### 1.4 实测拟合诊断（forward，cutoff 2026-09-01）

| 量 | 实测值 |
|---|---|
| 入样局数 `n_games` | **9,653** |
| 队伍数 / 英雄数 | 79 / 133 |
| 有效权重和 `Σ s_i` | 860.1591 |
| β min / max | **−0.65995 / +0.50092** |
| β mean / std | 3.17e−17 / **0.23025** |
| `n_iter` | 84 |
| **side 系数 γ** | **−0.04012** |
| intercept | −0.02657 |
| **拟合耗时** | **0.522–0.588 s**（单次调用 0.547 s） |
| 每个 ctx 拟合次数 | 1 |

γ 为负仅是“team1 为蓝”在历史样本上的条件关联，不能解读为蓝方优势的结论。

---

## 2. 三个算法的系数归一化

所有算法最终都调用 `legal_probs(scores, task.legal_mask)`：非法动作**恰为零**，合法动作
为正且和为 1。`recent-window prior` 为
`log1p(window_counts(as_of, phase)) + 0.5·log(clip(meta_rate, 1e−4, 1))`。

### 2.1 `btl_hero_strength` （surrogate=True）

- pick：`softmax(β)`；ban：`softmax(−β)`（预注册 §2 的“−β 或对称强度”选项，按题面实现为 −β）。
- 与 recent-window prior 在**归一化对数概率空间**按固定权重混合：
  `scores = 0.5·log_softmax(±β) + 0.5·log_softmax(recent-window scores)`。
- `task.meta` 记录 `btl_cutoff / btl_fit_status / btl_n_fit_games`。

### 2.2 `btl_lineup` （surrogate=True）

- 与 `ilp_lineup` **相同的结构、求解器、节点上限与 meta bookkeeping**：
  `kplbp.optimizer.optimize_lineup`、`node_limit = ctx.ilp_node_limit`（默认 200）、
  选中英雄 `+4.0`、成功时 `task.meta["ilp_status"] = solution["status"]`，
  异常时同样的 `greedy_fallback:{ExceptionType}` 与 `ctx.greedy_lineup`。
- **唯一变量是 pick 步的系数来源**：`meta_pick_rate` → **min-max 归一化到 [0,1] 的 β**，
  即 `c_h = (β_h − min β)/(max β − min β)`（退化/常量向量取 0.5），再 `10.0·c_h` 作为 ILP 系数。
  用 min-max 而非 sigmoid 是为了保留完整序关系并与 meta rate 的 [0,1] 量纲一致。
- **ban 步完全回退到 `meta_ban_rate`**，与 `ilp_lineup` 一致；因此这不是 ban 步上的纯受控交换
  （预注册/H2 的解释必须带此限制）。合成表无 lane archetype 时同样走 greedy fallback。

### 2.3 `btl_one_step` （surrogate=True）

- 行为先验逐字镜像 `algo_search._policy_prior`：
  `sqrt(window_counts+1)·(0.05 + clip(meta_rate,0,∞))`，非法动作置零并归一化。
- 优势用 BTL 胜率：`p = σ(Σβ_own − Σβ_opp + γ)`，按行动方换算为“我方胜率”。
  非 full 信息模式下对手隐藏 pick 视为空，与 `one_step_rosmo` 的公开信息口径一致。
  - pick：`A_h = p(own+[h] vs opp) − p(own vs opp)`；
  - ban：`A_h = p(own vs opp) − p(own vs opp+[h])`（剥夺对手该英雄带来的我方胜率增量）。
- 指数倾斜：`scores = log π_b + (A_h − mean(A)) / λ`，
  `λ = max(0.10, std(A))`（与 `one_step_rosmo` 相同的下界）。
- **预算级别与 `one_step_rosmo` 相同：每个合法动作恰好一次评估、零 sim**；
  记录 `btl_one_step_lambda / btl_one_step_evals / p1_search_sims = 0`。全程确定性。

---

## 3. 实测契约 / 运行时（真实 forward 任务）

配置：`games_with_nov.parquet`，`split=forward`，`as_of=2026-11-01`，
`train_cutoff=2026-09-01`，880 条决策 / 8 个系列赛 / 133 英雄，CPU，
Python 3.12.10、numpy 2.5.3、pandas 3.0.6、scipy 1.18.1、scikit-learn 1.9.1。

| 检查项 | btl_hero_strength | btl_lineup | btl_one_step |
|---|---|---|---|
| 输出 shape (133,) | 通过 | 通过 | 通过 |
| 非法质量最大值 | 0（精确） | 0（精确） | 0（精确） |
| `sum(p)−1` 最大偏差 | 5.55e−16 | 4.44e−16 | 6.66e−16 |
| 合法分量最小值 | 3.31e−04 | 1.07e−03 | 8.75e−05 |
| 全部有限值 | 通过 | 通过 | 通过 |
| 单 seed 总耗时 / 880 决策 | 0.747 s | 21.227 s | 1.037 s |
| 每决策均值 / p95 / 最大 | 0.846 / 0.948 / 212.0 ms（最大含首次拟合） | 24.12 / 61.15 / 74.74 ms | 1.175 / 2.102 / 3.826 ms |
| 4 seed 合计（42/43/44/45） | 5.327 s | 85.116 s | 3.829 s |

- **确定性**：两个独立新建的 ctx 在 880×3 个决策上输出逐元素最大差 **0.0**；
  β 逐元素差 **0.0**；同 ctx 重复调用差 **0.0**。
- **ILP bookkeeping 对齐**：每 seed 440 个 pick 步 `ilp_status="optimal"`、440 个 ban 步不写
  `ilp_status`，与 `ilp_lineup` 完全一致；无 greedy fallback。
- **合成数据鲁棒性**（`builder=None`）：fit 状态为 `unavailable`、β 全零，
  三个算法在 64 条合成决策上仍返回零非法、归一化的分布（ILP 走有记录的 greedy fallback）。
- 三个 spec 的 `surrogate=True`；`reused_asset` / `caveats` 已随注册写入 manifest。

---

## 4. 这些结果**不能**证明什么（明确边界）

1. **β 不是因果强度**。它是从胜负中学到的相关性系数；即使已联合估计 79 个队伍效应，
   仍与选手、版本、BP 顺序、阵容协同混杂。β 的符号/大小不能解读为“该英雄本身使胜率提高多少”。
2. **不是可信胜率模型**。`σ(Σβ_own − Σβ_opp + γ)` 是 BTL 代理概率，未做校准检验、
   未做时间外 win-rate 验证（本仓库最佳胜率 AUC 仅约 0.61），因此不能据此宣称真实对局收益。
3. **不做 OPE、不宣称上线收益**。没有 IPS/DR 离线评估、没有置信的 Q、没有策略价值保证；
   ROSMO/搜索的任何理论保证（含 Atari 的 5.6%/+43%）不迁移到这里。
4. **不是部署选择器**。`SelectorAssist` / v9 集成 / 冻结 checkpoint 未接线；三个算法都是 surrogate。
5. **指标只是与重建教练动作的一致率**。历史归档只给出最终 pick/ban 集合，顺序由模板重建；
   ban 列表偶有缺失，top-3/Top-3 的一致性提升不等于“ coaching quality”或“胜率”提升。
6. **H2 不是纯受控交换**：`btl_lineup` 只在 pick 步换系数，ban 步与 `ilp_lineup` 同用 meta-ban prior。
   任何 H2 差异只能归因于 pick 步，不能声称“全 BP 只换价值输入”。
7. **ban 端 `softmax(−β)` 是预注册指定的对称规则**，其“剥夺”语义只是符号约定；
   实测未证明它比 `softmax(+β)` 更接近教练 ban。
8. **H1/H3/H4 的判定仍需 runner 的系列赛聚类 bootstrap**（n-boot=5000，4 seed）；
   本文件只报告拟合与契约实测，**没有**跑完整的对照 benchmark，因此**没有** Top-3 ΔCI 结果，
   不能据此宣称任一 H1–H4 成立或失败。
9. **样本与时间范围有限**：forward 只有 8 个系列赛 / 880 决策，拟合数据止于 2026-09-01；
   对版本更替、新英雄、冷门阵容的外推未经验证。γ≈−0.04 不能作为“蓝方无优势”的结论。
10. **hidden/blind 条件下**对手阵容不可见，BTL 概率只用公开 pick，价值信息更少；
    该条件下的结果不可与 full-info 条件直接比较。
