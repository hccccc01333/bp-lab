# 预注册协议：ILP 结构性基线 vs selector（2026-11-19）

> 状态：**结果尚未运行**。本协议在 `scripts/experiment_ilp_baseline.py` 执行之前写定。
> 数据源自单局面 demo（`reports/ilp_demo_single_position.md`）的后续问题：
> 「纯结构约束 + 规则价值系数」能否在固定集上超过教练模仿选择器？
> 这是**代理目标诊断**，不是部署候选；实验 A 的 NO-GO 与部署 v29np 均不受影响。

## 1. 研究问题与判定边界

- 问题：在**同一候选池**内，把选择器的排序换成「ILP 在分路硬约束下最大化规则价值分」，
  与教练实际 pick 的一致率是升、降还是无证据？
- 表述边界：一致率不是胜率，不是「优化赢过教练」；系数是规则分，不是可信价值模型
- 无论结果如何：不改部署、不宣称胜率提升。

## 2. 固定集（冻结，不重采样、不重推理）

- `reports/bo7_blind_states_oos.json`（局面）∪ `reports/bo7_blind_ours_raw_oos.json`（v29np top-8），
  按 `(match_id, game, step)` 对齐；纯 OOS 2026-11 BO7，8 个大场 / 44 局 / 880 行。
- **只用 pick 行且排除 game-7 盲选**：440 行，8 个大场（60/60/60/60/60/60/40/40）。
- 行数、行序、top-8 列表全部来自既有产物；本实验不再调用模型，不训练、不调参。

## 3. 系数与约束（先写死，不看结果再改）

- 规则分：$c_i = 0.7\,\text{meta}_i + 0.3\,\text{caps}_i$，
  meta = `data/processed/91m/meta_prior.npz` 按比赛日 as-of（见 §8 修订：先验表实际延到 2026-12-31，不能取最后一行），
  caps = `hero_capabilities_133.csv` 八维能力条非零个数 / 8。
  权重 0.7/0.3 沿用单局面 demo 与 V_SEARCH 的 meta 主导设定。
- 硬约束：仍缺的五个分路各恰好 1 人；候选必须出现在该局面 `availableHeroes`；
  已禁/选/跨局 fearless 由 `availableHeroes` 过滤（沿用盲测引擎口径）。
- 求解：`scipy.optimize.milp`；LP 松弛同步记录分数变量数（检验单纯形是否直接给出整数解）。

## 4. 对比臂（固定）

| 臂 | 候选池 | 排序规则 |
|---|---|---|
| **S0** selector | 自身 top-8 | 原样 top[0] / top[:3] |
| **S1** selector+分路过滤 | 自身 top-8 | 先删掉已覆盖分路的英雄，再按 selector 原序取 top-1/top-3 |
| **I1** ILP-同池（主） | 自身 top-8 | 解 $c^\top x$ 后按 $c$ 降序取选中英雄；选中数<3 时用剩余候选按 $c$ 补位 |
| **I2** ILP-全池（诊断） | 全部 `availableHeroes` | 同 I1；池更大，**不是公平对比**，只作上界参照 |

- I1 若无可行解（top-8 未覆盖所有缺分路），**回退到 S0 的 top-1/top-3** 并计入 infeasible 率，
  不改写候选、不放宽约束。
- 下一手推荐 = 选中英雄中 $c$ 最高者（与单局面 demo 一致）。

## 5. 指标与判定规则

- 主指标：pick 行 Top-3 与教练动作的一致率；Δ = I1 − S0。
- 次级：Top-1、I1 相对 S0 的改动率、infeasible 率、S1/I2 的 Δ、逐大场 Δ。
- 不确定性：按大场（8 个 cluster）bootstrap 2000 次，报告 Δ 的 95% CI；
  与项目既有盲测协议一致（[bo7_blind_oos.md](../reports/bo7_blind_oos.md)）。
- **通过规则**：Δ>0 且 cluster bootstrap CI 下界 >0，才记为「有正向证据」；
  否则记为「未观察到增益」。8 个 cluster 的 CI 会很宽，这是已知限制，不靠增采样补救。

## 6. 已知限制（预注册）

1. 系数是规则分，非可信胜率价值；实验 A 的 NO-GO 仍然有效。
2. meta 用最后一个可用日期，对 11 月 OOS 是滞后代理。
3. 只评 pick 行；ban 的「拆组合/封克制」不进 $\max c^\top x$ 模型。
4. 静态一次性优化，不是序贯对抗博弈；对手后续 pick 会改写可行域。
5. 单局面 demo 已显示：分路结构性对、英雄身份错（0/5 重合）；本实验检验该现象是否普遍。

## 7. 产物与复现

```
docs/ilp_baseline_protocol.md          # 本文件
scripts/experiment_ilp_baseline.py     # 实验脚本
reports/ilp_baseline_results.md/.json  # 结果
```

```bash
python -I scripts/experiment_ilp_baseline.py
```

## 8. 修订记录（2026-11-19，首次运行前）

- 初稿误以为 `meta_prior.npz` 停在 10 月，写了「取最后一个可用日期」。核对后发现日期延到 **2026-12-31**，
  对 11 月 OOS 是未来信息 → 改为**按比赛日 as-of**（match_id 前 8 位解析日期，取 `dates ≤ 该日` 的最后一行）。
- 此修订在看到任何实验结果之前完成；首次执行使用 as-of 版本。
- 因系数改变，初稿的「固定系数」描述以本节为准；其余规则（候选池、臂、指标、判定）不变。

## 9. 二次追加：用户本地既有优化器原型作为新臂（结果未运行）

用户本地已有同一计的原型（`docs/OPTIMIZER.md`、`src/kplbp/optimizer.py`：
P0 线性 / P1 配合项线性化 / P2 鲁棒 maximin，自带两阶段单纯形 + 分支定界，
P2 时间外检验 −1.1pp、`generalizes=false`）。为交叉验证，在同一 440 行固定集追加三臂：

| 臂 | 系数 | 模型 |
|---|---|---|
| **O0** | `hero_coefficients`（0.5 能力标签 + 0.5 Beta 收缩胜率优势，prior_games=20） | P0 线性 |
| **O1** | 同 O0 + `pair_synergies`（min_games=30、max_pairs=20、prior_games=8、weight=1.0） | P1 |
| **O2** | 同 O0 + `counter_signals`（min_games=30、max_pairs=20）+ `opponent_scenarios`（max_scenarios=10、min_games=3） | P2 maximin，overlap_penalty 用默认 10 |

- 系数/信号一律 **as-of**：只用 `date < 决策日` 的 `games.parquet` 比赛，8 个决策日各算一份并缓存。
- 公平性：三臂都把 `availableHeroes` 中**不在 selector top-8** 的英雄传入 `unavailable`，
  与 S0/I1 用同一个 8 人候选池；`lanes` 传**当前仍缺的分路**（与 I1 一致，不强制补满已覆盖分路）；
  只改系数与模型。初稿未写明 `lanes`，试跑发现全 5 路强制会带来大量结构性不可行，
  故在看到任何正式结果前补此约定。
- 排名：取求解出的 5 路阵容，按其自身系数降序排 top-3 / top-1（与 I1 口径一致）。
- 求解失败或无阵容 → 回退 S0 并计入失败率，不放宽约束。
- 指标与判定同 §5（Top-3、大场 cluster bootstrap、Δ>0 且 CI 下界>0 才算正向证据）。
- 边界：这些系数是描述性统计（不是因果强度），P2 不是完整博弈树；只作代理目标诊断。

产物：`scripts/experiment_optimizer_arms.py`、`reports/optimizer_arms_results.md/.json`。

## 10. 三次追加：系数来源扫描（窗口 / 收缩），结果未运行

动机（均来自用户本地新研究）：
- `reports/league_cutoff.md` / `selector_window_ablation.md`：近期窗口（约 2 个月）训练
  比全历史 Top-3 高 2.85–3.52pp，版本漂移真实存在；
- `reports/leak_audit.md`：91m 快照信号 1 天衰减，as-of 必须严格；
- `docs/search_credible_judge.md`：可信裁判对候选的区分度远大于 base（std 0.113 vs 0.030），
  硬重排大幅偏离教练 —— 怀疑系数"尖锐且过期"是优化器失败的原因。

问题：**把 P0 的胜率系数从全历史换成近期窗口 / 更强收缩，能否挽回 ILP 的教练对齐？**

| 配置 | 系数 | 说明 |
|---|---|---|
| W_full | 全历史，`prior_games=20` | §9 的 O0 基线 |
| **W_60（主）** | 决策日前 60 天窗口，`prior_games=20` | 对齐部署 selector 的约 2 个月窗口 |
| W_30 / W_120 | 30 / 120 天窗口 | 探索性 |
| W_full_s100 | 全历史，`prior_games=100` | 探索性：更强收缩降低噪声 |

- 固定集、候选池、缺分路、求解器、指标、bootstrap、判定规则全部沿用 §9；
  只改系数估计的时间窗 / 先验强度。
- 严格 as-of：窗口上界为决策日（不含当日），与 §9 一致；`games.parquet` 存档止于 10-27，
  11 月决策窗口只含历史比赛，不外推。
- **主对比 W_60 − W_full**：Δ>0 且大场 cluster bootstrap CI 下界>0 才算正向证据；
  W_30/W_120/W_full_s100 只作探索性诊断，不据此下结论。
- 额外记录系数尖锐度：每个决策 top-8 候选的系数标准差，按臂求均值；
  用来检验「尖锐度↑ ↔ 对齐↓」的机制假设（描述性，非因果）。

产物：`scripts/experiment_coefficient_windows.py`、`reports/coefficient_windows_results.md/.json`。
