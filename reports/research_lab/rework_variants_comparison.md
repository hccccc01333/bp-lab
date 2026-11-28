# BP Research Lab V1 — 8 个 hero-rework 数据变体的统一 benchmark 对照

> **DATA vs RESULTS 分列。** 本节所有数字来自 BP Research Lab V1 的统一协议；
> `reports/bc_rework/summary.md` 与 `reports/outcome_rework/summary.md` 是 game-level
> 口径的另一条研究线，**不与本表混算、不互相引用指标**。未运行的模型写 `—`，绝不填 0。

## 0. 协议（与 A01–A06 逐项一致）

| 项目 | 取值 |
| --- | --- |
| 任务接口 | `coach_prediction` / `BPPolicy.fit+predict` |
| 数据版本 / 切分 | `bp_dataset_v1` / `forward_v1` |
| 规则集 | `kpl_global_bp`（跨局 Fearless + 第七局盲选） |
| 时间切分 | train `<2026-09-01`，val `2026-09..10`，test `2026-10-01..11-01`，forward `2026-11`（保留盲测） |
| 候选池 | `full_legal_pool`，全部臂 `candidate_coverage=1.0` |
| 样本预算 | train/val/test 各 160 手（`--sample 160`），`max_train_tasks=4000` |
| 随机性 | seed=42，聚类 bootstrap `n_boot=500`，`series_id` 聚类 + 符号检验 |
| 主指标 | Top-3；同时报告 Top-1/Top-5、NLL、Brier、ECE、覆盖率 |
| 配对基线 | 归档的 A01（`BP-A-REC-001`）在同一 160 手 test 上的预测；不重拟合、不填 0 |
| 统一载体 | A01 Frequency/Markov（确定性）；**唯一变化是训练语料及其声明的逐手调整** |

评测集固定为 A01 归档的 160 手 2026-10 决策（decision_id 逐条核对一致）。
因此配对差只反映训练侧差异，不受各语料 test 采样波动影响。
hero/soft 变体不改动 test 的合法动作空间：LEGACY/权重只在训练侧生效，
否则会破坏 `full_legal_pool` 的可比性。

## 1. 载体算法选择说明

只跑 **一个** 固定算法（A01 频率 + Markov）作为载体：它无随机优化、
无 LightGBM/sklearn 后端漂移，且在默认参数下逐位复现已归档 A01
（R01 的 Top-1/3/5 = 0.0813/0.1250/0.2438，配对差 0，见下表）。
若同时换算法和语料，小样本下的差异无法归因；A02 的排序器引入额外随机性，
不适合做单变量语料对照。模型的 mask/权重支持是显式 fit 参数，
不是对列或权重的静默忽略（见 `research/methods/statistical/rework_frequency.py`）。

## 2. 八个变体：数据与判定

| ID | 实验 ID | validity | 语料文件 | 处理 | 有效局数 | 丢弃局数 | train/val/test 决策 | 状态 / 判定 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| TIER_B | BP-RW-REC-001 | `rework_tier_b` | `games_valid_tier_b.parquet` | none | 2450 | 7407 | 160/160/160 | `ok` / `no_gain` |
| TIER_A | BP-RW-REC-002 | `rework_tier_a` | `games_valid_tier_a.parquet` | none | 500 | 9357 | 160/160/160 | `ok` / `supports_improvement` |
| HERO_B | BP-RW-REC-003 | `hero_mask_tier_b` | `games.parquet` | hero_mask | 9857 | 0 | 160/160/160 | `ok` / `supports_improvement` |
| SOFT_B | BP-RW-REC-004 | `soft_tier_b` | `games.parquet` | sample_weight | 9857 | 0 | 160/160/160 | `ok` / `supports_improvement` |
| HERO_SOFT_B | BP-RW-REC-005 | `rework_hero_soft_b` | `games.parquet` | both | 9857 | 0 | 160/160/160 | `ok` / `supports_improvement` |
| GLOBAL | BP-RW-REC-006 | `rework_global` | `games_global.parquet` | none | 1875 | 7982 | 160/160/160 | `ok` / `supports_improvement` |
| GLOBAL_STRICT_B | BP-RW-REC-007 | `rework_global_strict_b` | `games_global_strict_b.parquet` | none | 1859 | 7998 | 160/160/160 | `ok` / `no_gain` |
| GLOBAL_HERO_SOFT_B | BP-RW-REC-008 | `rework_global_hero_soft_b` | `games_global.parquet` | both | 1875 | 7982 | 160/160/160 | `ok` / `supports_improvement` |

未归档（未运行）的变体所有指标为 `—`。

## 3. 结果：Top-1/3/5、NLL、覆盖率、配对差与 95% CI

配对差 = 本变体 Top-3 − 归档 A01（tier_b）Top-3；CI 为 39 个 series 聚类的 bootstrap 95% 区间。

| 变体 | Top-1 | Top-3 | Top-5 | NLL | 候选覆盖率 | ΔTop-3 vs A01 [95% CI] | 聚类 | 符号检验 p | 判定 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| TIER_B (BP-RW-REC-001) | 0.0813 | 0.1250 | 0.2437 | 5.086 | 1.000 | 0.0000 [+0.0000, +0.0000] | 39 | nan | `no_gain` |
| TIER_A (BP-RW-REC-002) | 0.1187 | 0.2437 | 0.3625 | 4.508 | 1.000 | 0.1572 [+0.0729, +0.2509] | 39 | 0.0192 | `supports_improvement` |
| HERO_B (BP-RW-REC-003) | 0.1062 | 0.1812 | 0.2687 | 4.989 | 1.000 | 0.0918 [+0.0177, +0.1745] | 39 | 0.0309 | `supports_improvement` |
| SOFT_B (BP-RW-REC-004) | 0.0750 | 0.1938 | 0.2750 | 4.913 | 1.000 | 0.1183 [+0.0323, +0.2155] | 39 | 0.0075 | `supports_improvement` |
| HERO_SOFT_B (BP-RW-REC-005) | 0.1062 | 0.1938 | 0.2750 | 4.955 | 1.000 | 0.1233 [+0.0277, +0.2262] | 39 | 0.0192 | `supports_improvement` |
| GLOBAL (BP-RW-REC-006) | 0.0750 | 0.2062 | 0.3125 | 4.796 | 1.000 | 0.1076 [+0.0407, +0.1940] | 39 | 0.0352 | `supports_improvement` |
| GLOBAL_STRICT_B (BP-RW-REC-007) | 0.0375 | 0.1562 | 0.2062 | 5.197 | 1.000 | 0.0495 [-0.0132, +0.1333] | 39 | 0.2668 | `no_gain` |
| GLOBAL_HERO_SOFT_B (BP-RW-REC-008) | 0.0875 | 0.1875 | 0.2875 | 4.938 | 1.000 | 0.0709 [+0.0128, +0.1361] | 39 | 0.0574 | `supports_improvement` |

## 4. 与 A01–A06 排行榜的同口径比较

A01–A06 数字直接读自 `reports/research_lab/BP-A-REC-00{1..6}/metrics.json`；
R01–R08 是本次归档。两者共享同一 test 分、同一 A01 配对基线、同一聚类 bootstrap。

| 实验 | 算法 / 语料 | Top-3 | ΔTop-3 vs A01 [95% CI] | 覆盖率 | 判定 |
| --- | --- | ---: | --- | ---: | --- |
| A01 | Frequency / Markov | 0.1250 | 基线（vs uniform +0.0382 [-0.0207, +0.1026]） | 1.000 | `no_gain` |
| A02 | LightGBM Ranking | 0.2437 | +0.1300 [+0.0506, +0.2257] | 1.000 | `supports_improvement` |
| A03 | Hero Embedding + Linear | 0.1313 | +0.0050 [-0.0499, +0.0538] | 1.000 | `no_gain` |
| A04 | Two-Tower | 0.0938 | -0.0341 [-0.0955, +0.0278] | 1.000 | `no_gain` |
| A05 | Transformer | 0.0750 | -0.0440 [-0.1144, +0.0390] | 1.000 | `no_gain` |
| A06 | v29np (deployed reference) | — | — | — | `pending_reproduction` |
| TIER_B | 载体 A01 / rework_tier_b | 0.1250 | +0.0000 [+0.0000, +0.0000] | 1.000 | `no_gain` |
| TIER_A | 载体 A01 / rework_tier_a | 0.2437 | +0.1572 [+0.0729, +0.2509] | 1.000 | `supports_improvement` |
| HERO_B | 载体 A01 / hero_mask_tier_b | 0.1812 | +0.0918 [+0.0177, +0.1745] | 1.000 | `supports_improvement` |
| SOFT_B | 载体 A01 / soft_tier_b | 0.1938 | +0.1183 [+0.0323, +0.2155] | 1.000 | `supports_improvement` |
| HERO_SOFT_B | 载体 A01 / rework_hero_soft_b | 0.1938 | +0.1233 [+0.0277, +0.2262] | 1.000 | `supports_improvement` |
| GLOBAL | 载体 A01 / rework_global | 0.2062 | +0.1076 [+0.0407, +0.1940] | 1.000 | `supports_improvement` |
| GLOBAL_STRICT_B | 载体 A01 / rework_global_strict_b | 0.1562 | +0.0495 [-0.0132, +0.1333] | 1.000 | `no_gain` |
| GLOBAL_HERO_SOFT_B | 载体 A01 / rework_global_hero_soft_b | 0.1875 | +0.0709 [+0.0128, +0.1361] | 1.000 | `supports_improvement` |

A06 的 `—` 是历史结论：部署对照组无法忠实接线（`pending_reproduction`），
不是 0 分，也不抄受限候选池的 35.6%。

## 4b. 同一语料家族内部的配对处理效应

上面的 Δ 全部相对 A01（tier_b），同时包含了「换语料池/时间跨度」与「处理」两类效应。
下表在同一 base corpus 内只改变处理，配对差 A−B 的 CI 直接检验处理本身：

| 对比 (A vs B) | 含义 | ΔTop-3 [95% CI] | 聚类 | 符号检验 p |
| --- | --- | --- | ---: | ---: |
| SOFT_B vs HERO_B | 同一全量语料：软降权 vs LEGACY 屏蔽 | +0.0265 [-0.0289, +0.0984] | 39 | 0.6875 |
| HERO_SOFT_B vs SOFT_B | 同一全量语料：叠加 LEGACY 屏蔽 | +0.0049 [-0.0237, +0.0414] | 39 | 1.0000 |
| GLOBAL_STRICT_B vs GLOBAL | 同一全局切点：严格整局作废 | -0.0581 [-0.1101, -0.0089] | 39 | 0.0963 |
| GLOBAL_HERO_SOFT_B vs GLOBAL | 同一全局切点：LEGACY + 软降权 | -0.0367 [-0.1074, +0.0003] | 39 | 0.3750 |

判定说明：Lab 规则对「CI 不跨 0 但方向为负」仍记 `no_gain`，方向只写在 CI 里，不另设「有害」标签。

注意：A01 归档里的 `unfiltered` 敏感性结果（同一 test、只换训练语料，Top-3=0.18125）
与本表的全量语料臂共享 base corpus，但它没有逐手预测归档，因此只能作为点估计对照，
不能进入配对 CI 表。

## 5. 关键结论与混淆因素

1. **载体可复现**：R01 用 A01 算法 + tier_b 语料逐位复现归档 A01（Top-1/3/5、NLL 完全一致，
   配对差 0）。因此后续 R02–R08 的差异只来自训练侧。
2. **相对 A01 的多数正向判定不等于「清洗有效」**：tier_a 与三个 global 臂的训练日期跨度是
   2025-08/09→2026-08（见各归档 `leakage_audit.split_ranges.train`），而 A01 tier_b 的训练跨度是
   2023-05→2026-08；语料池更接近 2026-10 的 test，会天然抬高 Top-3。全量语料臂（HERO_B/SOFT_B/HERO_SOFT_B）
   的 +0.09~+0.12 也主要复现了 A01 已有敏感性结论：unfiltered 训练让同一干净 test 的 Top-3 从
   0.1250 升到 0.18125（+0.0562）。**这是数据池/时间跨度效应，不是重做清洗带来的收益**。
3. **同一 base corpus 内的处理效应才是清洗本身**：见 4b 表。LEGACY 屏蔽在全量语料上几乎没有
   额外增益（与 unfiltered 点估计 0.18125 持平）；软降权有小幅点估计提升；全局切点上叠加处理
   也未超过单纯 global。
4. **严格过滤并非免费收益**：GLOBAL_STRICT_B 相对 A01 只有 +0.0495 且 CI 跨 0（`no_gain`），
   绝对 Top-3 0.1562 明显低于 GLOBAL 的 0.2062；这与 game-level 报告「过滤付出样本量代价」
   方向一致，但**数字不可与 game-level 报告互比**。
5. **正向判定仍带 V1 局限**：所有臂共享 `meta_rate_asof_leak=True`；每臂仅 160 手、39 个聚类；
   判定为 `supports_improvement` 只表示在本协议下配对 CI 不跨 0，不能升级为已验证胜利。

## 6. 支持情况、失败与边界

- 成功跑通 8/8 个变体：TIER_B、TIER_A、HERO_B、SOFT_B、HERO_SOFT_B、GLOBAL、GLOBAL_STRICT_B、GLOBAL_HERO_SOFT_B。
- 未跑通 0 个：无。
- 标准 V1 runner 仍显式拒绝 hero_mask / soft 类 validity（`NotImplementedError`）；
  只有 `research.experiments.rework_runner` 以 `apply_task_adjustments=True` 打开该通道，
  并把 mask / sample_weight 作为显式 fit 参数传入。LEGACY=0 语料**从不直接喂给 TaskBuilder**
  （否则 hero 0 会被静默换序、标签含义被破坏）。
- 任务缺少 `battle_id`；(match_id, game_no) 在 6 个历史 match_id 上重复 14 行。
  本次用 `research.datasets.rework_variants.stamp_battle_ids` 按该局专家英雄集合与
  语料行 pick/ban 集合的唯一重叠来消歧；无法唯一映射时抛 `NotImplementedError`，不猜。
- 所有 8 个臂共享 `meta_rate_asof_leak=True` 的 V1 已知局限（heroes.parquet 的 pick/ban 率是全历史口径）；
  正向结果最多记为 `supports_improvement`，不能升级为“已验证胜利”。
- 每臂 160 手是管线级烟测规模；CI 较宽，且与 game-level BC/outcome 报告不可比。

## 7. 归档索引（每实验 5 文件）

`config.yaml`、`metrics.json`、`predictions.parquet`、`model_metadata.json`、`comparison.md`
位于下列目录：

- `BP-RW-REC-001/`（TIER_B · rework_tier_b）
- `BP-RW-REC-002/`（TIER_A · rework_tier_a）
- `BP-RW-REC-003/`（HERO_B · hero_mask_tier_b）
- `BP-RW-REC-004/`（SOFT_B · soft_tier_b）
- `BP-RW-REC-005/`（HERO_SOFT_B · rework_hero_soft_b）
- `BP-RW-REC-006/`（GLOBAL · rework_global）
- `BP-RW-REC-007/`（GLOBAL_STRICT_B · rework_global_strict_b）
- `BP-RW-REC-008/`（GLOBAL_HERO_SOFT_B · rework_global_hero_soft_b）

