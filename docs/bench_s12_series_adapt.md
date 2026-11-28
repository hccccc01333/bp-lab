# S12 — 系列赛位置 / 对手前序信息代理打分器（实现与验证记录）

对应预注册：`docs/prereg_s12_series_adaptation.md`。
实现：`src/kplbp/bench/algo_series_adapt.py`（本任务只新建这两个文件，未修改任何既有文件）。

> **判读警告**：本文件记录的是**机制/契约验证**，不是 H1/H2/H3 的假设检验结果。
> 未运行 n-boot=5000 的聚类自助法，未输出 ΔTop-3 置信区间，因此**不支持任何
> “位置信息/对手前序信息带来增益”的结论**。

---

## 1. 注册与接口

两个打分器均通过 `kplbp.bench.algorithms.register` 在导入时注册，签名
`(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray`，返回值经
`legal_probs(scores, task.legal_mask)` 处理：非法项严格为 0，合法项严格为正且和为 1。

| 名称 | surrogate | caveats |
|---|---|---|
| `game_index_prior` | `True` | `MECHANISM TEST ONLY: descriptive conditional frequency, no win model, NOT the deployed selector.` + 附加范围说明（见下） |
| `opp_adapt_prior` | `True` | 同上（逐字相同字符串） |

附加范围说明（registered `caveats` 尾句）：tyzy 对位表是固定的外部描述性 head-to-head
查表（`win_rate` 以 0.5 为中心、`n_matches` 收缩），不是拟合的胜率模型；不声称任何比赛
胜率增益。Coach 动作由最终 pick/ban 集合重建，与其一致度不是决策质量或胜率质量的估计。

`__all__` 同时导出 `game_index_bucket`、`training_cutoff`、`fit_game_index_counts`、
`series_opponent_usage`、`load_pair_counter_table`、`MANDATORY_CAVEAT`，便于审计。

**集成提示**：runner 的显式可选模块列表不在本次写入范围内。需在 runner（或
`kplbp.bench.algorithms`）中加一行 `import kplbp.bench.algo_series_adapt  # noqa: F401`
才会进入 `registry()`。本验证脚本显式导入该模块，故不依赖改动既有文件。

---

## 2. 精确条件化规则

### 2.1 共享：训练截断

```
lag     = max(2, task.spec.snapshot_lag_days)
cutoff  = min(ctx.train_cutoff[:10], lagged_snapshot_date(task.as_of_date, lag))
eligible_games = { g : g.date_str < cutoff }          # 严格早于，绝不含当日
```

实测：`as_of 2026-11-01 → cutoff 2026-09-01`；`2026-09-01 → 2026-08-30`；
`2026-08-15 → 2026-08-13`（`ctx.train_cutoff = 2026-09-01`）。
forward 配置下 eligible games = 9653 / 9901。

### 2.2 `game_index_prior`

1. **桶**：`bucket = min(5, max(1, game_index)) - 1`，即 1→0、2→1、3→2、4→3、5+→4。
   实测 game_index 1..7 → `[0,1,2,3,4,4,4]`。
2. **条件频数**：`counts[phase, bucket, hero]`，`phase=0` 为 ban、`1` 为 pick；
   blue/red 两侧合并，仅以 game_index 桶为条件变量；逐场累加
   `picks_blue/picks_red → phase=1`，`bans_blue/bans_red → phase=0`。
   只使用 §2.1 的 eligible games，按 `cutoff` 缓存在 ctx 上。
3. **平滑目标（近期窗口先验）**：
   ```
   q = log1p(max(window_counts(as_of, phase), 0)) + 0.5*log(clip(meta_rate, 1e-4, 1))
   p = exp(clip(q - max(q), -40, 0));  p /= sum(p)
   ```
   `meta_rate` 取 `meta_ban_rate`（ban）或 `meta_pick_rate`（pick）。
4. **Dirichlet 平滑**（`SMOOTH_ALPHA = 100.0`）：
   ```
   c = counts[phase, bucket]
   smoothed = (c + 100*p) / (sum(c) + 100)
   scores   = log(clip(smoothed, 1e-12, 1))
   output   = legal_probs(scores, mask)
   ```

### 2.3 `opp_adapt_prior`

**起点（近期窗口 log prior）**：
`scores = log1p(max(window_counts(as_of, phase),0)) + 0.5*log(clip(meta_rate,1e-4,1))`。

**对手前序使用频数**（`series_opponent_usage`）：
- 从 `ctx.builder.games` 取同 `match_id`、**`game_no < task.game_index`（严格更早）**的行；
  当前局对手队伍由当前局行的 `red_team_id`（本方 blue 时）或 `blue_team_id`（本方 red 时）
  确定，并按队伍跨局重映射 side（队伍会换边）。
- `pick_freq[h]` = 更早局中对手队伍 pick 英雄 h 的次数（即 fearless `state.used` 池）；
  `used_freq[h] = pick_freq[h] + 0.5 * (更早局中对手 ban h 的次数)`（`BAN_USE_WEIGHT=0.5`）。
- 回退：games 表不可用或更早局使用为空（例如 game 1）时，用
  `state.used(opp_side)`（pick，权重 1）与 `state.bans(opp_side)`（ban，权重 0.5）。
- 缓存键 `(series_id, game_index, side)`；同系列的过滤子表也缓存在 ctx 上。

**ban 端**：
`scores += 1.2 * used_freq / max(used_freq.max(), 1)`（`BAN_BUMP_WEIGHT=1.2`）。
**关键交互**：benchmark 的跨局 ban pool 规则把“对手此前 pick 过的英雄”在 ban 步上标为
非法（`DraftState.legal_mask`）。实测 **440 个 ban 决策中 0 个**存在合法的
“对手此前 pick 过的英雄”；因此该分量的 bump 全部被 mask 归零，**实际生效通道只有
对手更早局 ban 过的英雄**（这些仍合法）：440 个 ban 决策中 **360 个**至少有 1 个合法的
对手-used（含 ban）英雄。game 1 的 80 个 ban 决策因无前序局，与 `recent_window_prior`
逐元素相同。该交互记录在 `task.meta`（`s12_usage_source` 等），未被隐藏。

**pick 端（对位表，若可用）**：
- 来源 `data/processed/tyzy_pair_stats.parquet`（40206 行，列含 hero_id、other_hero_id、
  relation、win_rate、n_matches），仅取 `relation == "matchup"`。
- 重复行（同一 (hero_id, other_hero_id) 最多 5 行，源于不同 position）以
  `n_matches` 加权平均 `win_rate`、`n_matches` 求和做确定性聚合；
  源表 133 个英雄 ID 与动作空间 133 个英雄**完全覆盖**。
- `wr[i,j]` = 英雄 i 对英雄 j 的描述性 head-to-head `win_rate`；
  `conf[i,j] = n_matches/(n_matches+500)`（`PICK_CONF_PSEUDO=500`）；
  缺失对 `wr=0.5, conf=0`（贡献严格为 0）。实测 `wr∈[0.3006,0.6994]`，
  `conf>0` 的对数 16556；并验证反对称性：`wr[h,o]+wr[o,h]≈0.5`
  （16694 个对称对，相关系数 −0.999999997），即 `win_rate` 确为 head-to-head 描述量。
- 权重 `w = pick_freq / sum(pick_freq)`（对手前序局 pick 频率）；
  `counter[h] = Σ_o w[o] * conf[h,o] * (wr[h,o] − 0.5)`；
  `scores += 1.0 * tanh(8 * counter)`（`PICK_PAIR_SCALE=8`, `PICK_PAIR_WEIGHT=1`）。
- **不可用回退**：文件/列/ID 覆盖缺失时，
  `scores += 0.8 * tanh(log(smoothed_pick / p_recent))`，其中 `smoothed_pick` 为 §2.2 的
  game_index 条件频率平滑量（同 cutoff，pick phase），`p_recent` 为近期窗口先验概率。
  强制禁用对位表实测：440/440 个 pick 决策走 `conditional_frequency_fallback`，契约仍成立。

所有超参数固定、未在 KPL test/forward 标签上调优；无随机数，结果确定性。

---

## 3. 实测契约 / 运行时

**配置**：`TaskBuilder(games_path='data/processed/games_with_nov.parquet')`；
`TaskSpec(split='forward', bo=0, ban_count=0, as_of_date='2026-11-01', seed=42)`；
`ctx = AlgorithmContext(..., train_cutoff='2026-09-01', recent_window_days=60)`。
得到 **880 决策 / 8 系列 / 133 英雄**，phase = 440 ban + 440 pick，
game_index 分布 `{1:160, 2:160, 3:160, 4:160, 5:120, 6:120}`。

### 3.1 契约（全 880 决策）

| 检查 | `game_index_prior` | `opp_adapt_prior` |
|---|---|---|
| 输出 shape | `(880, 133)` | `(880, 133)` |
| 非法项绝对质量最大值 | `0.0`（严格） | `0.0`（严格） |
| 合法项最小值 | `3.358e-08` | `4.729e-06` |
| 合法项和 min / max | `1.0 / 1.0` | `1.0 / 1.0` |
| 全部有限 | 是 | 是 |
| 两个独立全新 ctx 的逐元素结果 | 按位相同（maxdiff 0.0） | 按位相同（maxdiff 0.0） |

补充：第二组随机抽样（seed=43，200 决策）契约同样通过；强制对位表回退路径契约通过。

### 3.2 运行时（CPU，Windows / Python 3.12.10 / numpy 2.5.3 / pandas 3.0.6）

缓存预热后的 880 次逐决策实测（毫秒）：

| 算法 | mean | p50 | p95 | max | >50ms 次数 |
|---|---|---|---|---|---|
| `game_index_prior` | 0.418 | 0.317 | 0.641 | 3.186 | 0 |
| `opp_adapt_prior` | 0.459 | 0.349 | 1.176 | 4.100 | 0 |

一次性冷启动成本（每个 cutoff / ctx 只发生一次）：game-index 频数表拟合约 **748 ms**
（9653 场训练局）；对位表加载与聚合约 **41.6 ms**（40206 行 → 16556 个有效对）；
ctx 首决策 9.6 ms。优化前按 `(series_id, game_index, side)` 重复全表扫描曾出现单决策
~52 ms 的冷点；已通过缓存该系列子表消除，预热后 max 4.1 ms，满足
“确定性、CPU、典型 <50ms/决策”。

### 3.3 与基线差异（仅描述性，非显著性）

相对 `recent_window_prior` 的逐决策最大绝对概率差：
`game_index_prior` ban mean 0.1123 / max 0.2623，pick mean 0.0548 / max 0.1285；
`opp_adapt_prior` ban mean 0.0394 / max 0.2241（80 个 game-1 ban 完全相同），
pick mean 0.0146 / max 0.0292。差异存在但很小；**未做显著性检验**。

---

## 4. 结果不能证明什么（明确边界）

1. **不能证明 H1/H2 成立或 H3 成立/不成立**：本任务未运行 prereg 的 4-seed × 880
   决策评估、5000 次按系列聚类的配对 bootstrap、ΔTop-3 置信区间；§3.3 只是概率向量
   差异的描述性统计，不是性能增益，也不是 CI。
2. **不能证明位置信息或对手前序信息具有因果/预测价值**：`game_index` 与对手历史用法与
   队伍强度、版本、分路、当前局状态混杂；这里只是条件频率，相关性不等于因果或泛化增益。
3. **不涉及任何胜率主张**：`win_rate` 列是外部静态描述性聚合，来源年代未知、无法按本仓库
   as-of 截断，也未在 benchmark 标签上拟合；它不是训练出的胜率/价值模型。不能证明使用
   它会提升真实比赛胜率，也不能把它解释为“反制成功概率”。
4. **标签本身是代理**：除 2026-11 forward 的时序 `bp_list` 外，历史动作的槽位顺序由固定
   模板从最终集合重建；与重建动作的一致度不是教练真实决策质量，更不是对局质量。
5. **ban 端机制被规则结构性地削弱**：跨局 ban pool 使 0/440 个 ban 决策可以 bump 对手
   此前 pick 过的英雄，因此 prereg 中“ban 端提高对手高频（pick）英雄权重”这一具体机制
   在本基准中**不可检验**；可被检验的只有“对手更早局 ban 过的英雄”这一通道。
6. **样本极小**：44 局 / 8 系列 / 单赛事（2026-11 forward），可能的收益本来就很小；
   H4 的 JS 散度若后续计算也只报方向，不做显著性。
7. **不是部署选择器**：两者均为 surrogate，`SelectorAssist` / `SeqBlendRuntime` / v9
   集成 / 冻结 checkpoint / 91m 与选手辅助资产均未接入；离线一致度不能外推到线上效果。
8. **运行时结论受环境限制**：上述毫秒数仅在本机与当前缓存状态下成立；冷启动一次性成本
   可达 ~748 ms；语料或英雄表规模变化后需重测，不能据此承诺其它硬件上的延迟。
9. **本文件不修改 runner**：注册是否生效取决于使用方自行加入 import；未加入时
   `registry()` 看不到这两个名字。

---

## 5. 复现命令（只读取，不写仓库其它路径）

```python
import kplbp.bench.algo_series_adapt           # 触发 @register
from kplbp.bench.tasks import TaskBuilder, TaskSpec
from kplbp.bench.algorithms import AlgorithmContext, run_algorithm

b = TaskBuilder(games_path='data/processed/games_with_nov.parquet')
built = b.build(TaskSpec(name='s12-forward', split='forward', bo=0, ban_count=0,
                         as_of_date='2026-11-01', seed=42))
ctx = AlgorithmContext(table=built.table, hero_ids=built.hero_ids, builder=b,
                       train_cutoff='2026-09-01', recent_window_days=60)
for t in built.tasks:
    for name in ('game_index_prior', 'opp_adapt_prior'):
        p = run_algorithm(name, t, ctx)
        assert (p[~t.legal_mask] == 0).all()
        assert (p[t.legal_mask] > 0).all()
        assert abs(p[t.legal_mask].sum() - 1.0) < 1e-12
```
