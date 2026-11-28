# Research Lab V4：彻底 as-of（运行中）

> V3 已修复随时间变化的 meta 率，但仍是**从回溯清洗后的语料**统计的——
> 这本身又是一种泄漏：2026 年做的重做筛查，不能用来重建 2020 年当时可观测
> 的 pick/ban 率。V4 把 as-of 特征源改为**当时的全量公开比赛归档**。

## 1. V4 与 V3 的唯一.protocol 差异

| 维度 | V3 (`lagged`) | V4 (`asof_full`) |
| --- | --- | --- |
| meta 率来源 | `games_valid_tier_b.parquet`（2026 年回溯过滤） | `games.parquet` 全量公开归档，无回溯过滤 |
| 盲测 eval 来源 | `games_with_nov.parquet` | 同上（含 2026-11 全量公开比赛） |
| 时间滞后 | ≥ 2 天 | ≥ 2 天（不变） |
| 角色特征 | `heroes.parquet` 静态 | 同左（见下方核查） |

实现：`research/datasets/lagged_features.py::LaggedMetaRates.from_observable_games()`；
CLI：`--meta-rate-mode asof_full`；每个 task 记录 `meta_rate_mode` / snapshot；
`validity_audit` 写入 `meta_rate_mode=asof_full`、`meta_rate_asof_leak=False`
和 `role_annotation_asof=False`。V1/V2/V3 归档完全保留，互不覆盖。

## 2. 角色特征泄漏核查（结论：无时间泄漏可修）

- `hero_role_patch.json` 有 30 个 `unknown→默认分路` 的补丁，但**没有日期字段**；
- `heroes.parquet` 与 `heroes_before_role_patch.parquet` **完全相同**（逐列一致），
  这 30 个英雄在两份文件里都是 `unknown`——补丁从未落到当前英雄表；
- 因此 `role_onehot` 不携带"补丁之后的未来信息"，无法也不需要按日期回退。
  审计里写 `role_annotation_asof=False` 表示"非 as-of 构造"，
  而非"发现了泄漏"。这是数据限制，不是模型缺陷。

## 3. 预注册判定（跑批前写死）

1. V4 的结果只与 V4 内部互比（同协议、同起点、同种子），
   跨 V3 比较时只比较方向是否改变，不混排绝对分数。
2. A05 若在 V4 盲测仍为正且 3/3 CI 排除 0，则升级为"跨协议稳健领先者"；
   若反转则降级为 `insufficient_evidence`。
3. A02 若 V3 的负向盲测结果在 V4 重现，则确认其 +25.6pp 是小样本假象；
   若 V4 反转为正，则记为"对 meta 率构造敏感"，不得写固定结论。
4. R3 仍按 7 聚类规则降级 `insufficient_evidence`。
5. A06 仍为 `pending_reproduction`，不被 V4 覆盖。

## 4. 运行命令

```bash
python -m research.cli run --ids A01 A02 A03 A04 A05 --origin FINAL \
  --seeds 42 43 44 --max-train-tasks 50000 --meta-rate-mode asof_full \
  --out-dir reports/research_lab_v4_final
# R1 / R2 / R3 换 --origin 与 --out-dir
python -m research.cli run --ids A01 A02 A03 A04 A05 --blind-test \
  --eval-games-path data/processed/games_with_nov.parquet \
  --seeds 42 43 44 --max-train-tasks 50000 --meta-rate-mode asof_full \
  --out-dir reports/research_lab_v4_blind
```

## 5. 状态

运行中；结果将写入 `docs/RESEARCH_LAB_V4_RESULTS.md`，
汇总器 `python -c "from research.reports.formal_summary import *; ..."`
使用 `ORIGIN_DIRS_V4`。
