# 预注册协议：近期窗口优势的跨起点复现（Q1）

> 状态：**PREREGISTERED — 原始实验运行前写定**（2026-11-22）。
> **P0 修订（2026-11-24）**：发现原实现用全语料 `heroes.parquet` 静态率平滑近期窗口，
> 违反严格 as-of；该修订发生在重跑之前。原 2026-11-22 结果全部作废，不得用于判定。
> 承接 `docs/BP_RESEARCH_SYNTHESIS.md` Q1；已有窗口机制实验
> （`selector_window_sweep`、`decay_patch_windows`、S4）**全部只在单一 test=2026-10**，
> 跨滚动起点只做过浅模型 A01–A05（`docs/RESEARCH_LAB_V3_RESULTS.md`）与英雄级简化任务
> （`reports/league_cutoff.md`）。本协议只补这个空白，不重跑已有内容。

---

## 0. 结论权限（先读这一条）

当前版本契约状态：`bp_decision_asof_v1` **dataset_quality=degraded**，审计项 1（match 级赛事版本映射）
blocked，上线日期 gate② 未达标（见 `reports/version_integrity/certification_progress_20261121.md`）。
按 `docs/rolling_eval_protocol.md` §0 与 §2.2：

- 本实验**只能输出 DIAGNOSTIC / 历史口径复现**结果，不得写 ACTIVE、不得作为主结论、不得改部署；
- 所有指标是**与（重建的）教练动作的一致率**（A 层），不是胜率或决策质量；
- 2026-11 BLIND 集（forward）**本轮不碰**，保留给契约修复后的正式验证。

---

## 1. 问题与假设

**问题**：`recent_window_prior`（60 天近期窗口频率）相对静态 `meta_prior_lagged_91m` 的优势，
是否跨滚动测试起点稳定？该优势是否随时间增大（版本漂移机制的直接预测）？

- **H1（稳定性，主）**：四个起点上 ΔTop-3 = recent − meta 均为正，且至少 3/4 起点的
  按系列赛聚类 bootstrap 95% CI 下界 > 0；任何起点点估计为负即判 H1 不成立。
- **H2（增长，次）**：ΔTop-3 随起点日期递增；要求 O4 − O1 > 0 且该差值的聚类 CI 下界 > 0，
  并且三个相邻起点对全部非负（3/3）。否则记为 no_evidence，不做事后窗口调参。

两个假设**独立判定**；H2 不成立不推翻 H1。

## 2. 固定集与数据

- 语料：`data/processed/games.parquet`（9,857 局 / 2,571 大场，2020-03..2026-10）。
- 统一 benchmark harness：`scripts/bench_smoke.py` → `kplbp.bench.runner.main`。
- **唯一变量是测试起点**；算法、窗口长度（60 天）、91m 快照滞后（2 天）、全局 BP、seed、
  采样与统计口径全程固定。
- `recent_window_prior` 用 `AlgorithmContext.window_counts`，严格取 `[as_of−60d, as_of)`；
  仅对该窗口内 pick/ban 原始计数做 **Laplace（add-one）平滑**，再取 `log1p` 送入
  `legal_probs`。空窗口因此在合法动作上均匀。它**不得读取** `heroes.parquet` 的全语料
  `meta_pick_rate` / `meta_ban_rate` 或任何 as-of 当天及更晚的比赛。
- `meta_prior_lagged_91m` 用 `meta_prior_vector`，强制 snapshot ≤ as_of−2d。
- 因此，只有 **recent 臂的窗口频率**与 **lagged 91m 臂**满足上述日期约束；
  `meta_prior` 是已知有全语料泄漏的 sanity 臂，不参与 H1/H2 判定。不能表述为
  “双方（所有臂）无未来泄漏”。任务构建仍使用全语料英雄表/角色与重建标签，
  所以本次修订也不声称整个 harness 完全无未来信息。

## 3. 起点（唯一变化的量）

| 起点 | test 窗口 | as_of_date |
|---|---|---|
| O1 | 2026-04-01 .. 2026-05-01 | 2026-04-30 |
| O2 | 2026-06-01 .. 2026-07-01 | 2026-06-30 |
| O3 | 2026-08-01 .. 2026-09-01 | 2026-08-31 |
| O4 | 2026-10-01 .. 2026-11-01 | 2026-10-31（原 test，sanity anchor） |

实现：在独立实验脚本内原地修改 `kplbp.bench.tasks.DEFAULT_SPLIT_WINDOWS["test"]`，
每次调用 runner 后恢复；不改库内默认配置。原 O4 anchor（recent Top-3 0.285 /
静态 meta 0.153，Δ≈+13pp）产生于受污染的旧实现，**仅作历史参考，不再是 P0 修复后的
通过门槛**；本次以重跑数值为准，不得为复现旧 anchor 而调参。

## 4. 臂与统计

| 臂 | 角色 |
|---|---|
| `recent_window_prior`（60d） | 冠军 / 主干预 |
| `meta_prior_lagged_91m` | 主基线 |
| `meta_prior` | sanity（已知更弱，不参与判定） |

- seeds = 42 / 43 / 44 / 45；`--sample 100000`（不抽样，全量决策）；`--n-boot 2000`；
  按**系列赛聚类** bootstrap（harness 默认），CI 95%。
- 主指标 Top-3；Top-1 / NLL 为次要指标，不单独触发判定。
- 频率类算法对 seed 不敏感；若 4 seed 结果完全相同，记为确定性检查通过，不视为重复证据。
  每个起点只有一份决策集：`N` 个决策对应 `N` 个独立评分单元，4 seeds 不是 `4N` 个决策。
- **arm Top-3（micro）**：对该起点某臂在全部 seed 的逐决策 0/1 命中取平均；确定性时等价于
  单 seed。报告不得把 seed 数乘进决策数。**ΔTop-3（macro）**：先对每个 seed 计算
  `mean(recent_top3) − mean(meta_top3)`（两臂同决策、同 seed 配对），再对 4 个 seed 的
  delta 取均值。不得把 arm micro 与 delta macro 相减后冒充 macro delta。
- 每个 seed 的配对差在同决策上相减，再按系列赛整群重采样；报告区间为 4 个 seed
  cluster-bootstrap CI 的 `[min(low), max(high)]` 包络，并逐 seed 列出。该包络是确定性
  敏感性范围，不是 4 个重复决策带来的额外置信度。

## 5. 判定与 kill criteria

1. H1 **supported** ⟺ 4/4 起点点估计 > 0 且 ≥3/4 CI 下界 > 0；否则 `no_evidence`。
   任一起点点估计 < 0 → 记为机制不稳定，**不得**通过换窗口长度或换起点事后抢救。
2. H2 **supported** ⟺ O4−O1 > 0、该差值 CI 下界 > 0、且三个相邻点对全部非负（3/3）；否则 `no_evidence`。
3. 探索性臂（30d / 120d 窗口，如后续加跑）**不进入主判定**，不用于解释 H1/H2 的失败。
4. 不改变任何 checkpoint；本轮结果不得写入 ACTIVE 排行榜。

## 6. 已知局限（写入报告，不作为事后辩解）

1. 教练动作标签是 `build_sequence` 模板重建的，同队连选块内顺序不可辨（`docs/sequence_audit.md`）。
2. 单次单赛事语料；O1–O3 与 O4 的赛制/阶段构成不同，起点间差值含构成变化，不能纯归因于版本漂移。
3. `recent_window_prior` 是浅频率先验，不是部署 selector；本实验只检验机制的跨期稳定性。
4. 版本契约未认证（§0）；结果仅 DIAGNOSTIC。

## 7. 产物与复现

```
docs/prereg_window_rolling.md
scripts/experiment_window_rolling.py
tests/test_bench_window_prior_asof.py
reports/bench_window_rolling*/window_rolling_*/window_rolling_manifest_*.json
reports/bench_window_rolling*/window_rolling_*/O*/bench_*.json / *_per_decision.csv / *_summary.csv
reports/window_rolling_conclusion.md
```

```bash
python scripts/experiment_window_rolling.py --smoke     # 管线检查，不判定
python scripts/experiment_window_rolling.py             # 正式运行
python scripts/report_window_rolling.py                 # 按本预注册判定
```

所有输出带时间戳+uuid，不覆盖历史结果。若脚本崩溃或起点缺数据，写 `—` 并记录原因，绝不填 0。
