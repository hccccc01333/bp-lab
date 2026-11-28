# Research Lab V3：正式实验协议（已完成）

> 本文件记录协议与运行矩阵。**最终结果见
> [V3 结果报告](RESEARCH_LAB_V3_RESULTS.md)**；
> V2 的 160 手烟测结论见 [V2 报告](RESEARCH_LAB_V2_ASOF_REPORT.md)。

## 1. 与 V2 相同的口径

- 任务：`coach_prediction`，候选池 `full_legal_pool`，Top-3 为主指标。
- 语料：默认 `rework_tier_b`（2,450 局），V2 的 as-of meta 率
  （仅用 `date <= as_of-2` 的比赛），A06 仍挂起。
- 审计：逐决策 snapshot 日期、系列赛聚类 bootstrap（n_boot=500）、
  sign test、版本漂移审计；`—` 表示未跑/不可用，绝不写 0。

## 2. 升级项

| 维度 | V2 烟测 | V3 正式 |
| --- | --- | --- |
| 训练决策数 | 160（`--sample 160`） | **44,188**（`--max-train-tasks 50000`，无 `--sample`） |
| 测试决策数 | 160 | 3,300（FINAL）；各滚动起点不同 |
| 种子 | 42 | **42 / 43 / 44**，每 seeds 独立归档 |
| 时间切分 | 单一 FINAL 窗口 | **R1 / R2 / R3 / FINAL** 四个滚动起点 |
| 盲测 | 无 | **2026-11** 前向语料一次（`games_with_nov.parquet`，44 局） |
| 版本有效性 | 全局重做日期 + 只读审计 | 逐英雄 patch 对齐有效区间审计（V3 数据层） |
| 英雄级语料 | 未接线 | `hero_mask_tier_b` / `soft_tier_b` 等 8 变体经 rework-aware runner |

## 3. 滚动起点

| origin | train | val | test |
| --- | --- | --- | --- |
| R1 | < 2026-04-01 | 2026-04 | 2026-05 |
| R2 | < 2026-06-01 | 2026-06 | 2026-07 |
| R3 | < 2026-08-01 | 2026-08 | 2026-09 |
| FINAL | < 2026-09-01 | 2026-09 | 2026-10 |
| BLIND | < 2026-11-01 | — | 2026-11（独立语料，as_of 2026-11-30） |

## 4. 运行命令

```bash
# FINAL，3 种子，全量
python -m research.cli run --ids A01 A02 A03 A04 A05 --origin FINAL \
  --seeds 42 43 44 --max-train-tasks 50000 --meta-rate-mode lagged \
  --out-dir reports/research_lab_v3_final

# 滚动起点 R1 / R2 / R3（换 --origin 与 --out-dir）
python -m research.cli run --ids A01 A02 A03 A04 A05 --origin R1 \
  --seeds 42 43 44 --max-train-tasks 50000 --meta-rate-mode lagged \
  --out-dir reports/research_lab_v3_r1

# 2026-11 最终盲测（保留语料，只跑一次）
python -m research.cli run --ids A01 A02 A03 A04 A05 --blind-test \
  --eval-games-path data/processed/games_with_nov.parquet \
  --seeds 42 43 44 --max-train-tasks 50000 --meta-rate-mode lagged \
  --out-dir reports/research_lab_v3_blind
```

归档布局：`<out_dir>/<experiment_id>/seed_<N>/` 各 5 个文件，
另有 `<experiment_id>/multi_seed_summary.json`（均值/标准差/逐种子配对 CI）。
V1/V2 的扁平归档不被覆盖。

## 5. 判定规则（先于结果写死）

1. A02 的 +25.6pp 只有在 **FINAL 三配对种子 CI 均不跨 0**、且 **R1–R3 方向一致**
   时才升级为 `supports_improvement`；任何一起点反转记为 `insufficient_evidence`。
2. 2026-11 盲测是**唯一一次**保留语料评估；无论结果如何都写入报告，
   不允许事后换种子或换口径重跑。
3. A03–A05 若在多种子下仍 `no_gain`，归档为负结果，不做二次挖掘式挑选。
4. A06 在缺少素材前始终 `pending_reproduction`，排行榜写 `—`。
5. 英雄级语料变体使用 A01 carrier，指标只能与同 carrier 的变体互比，
   不得与 A02 等算法结果混排。

## 6. 归档状态（全部完成）

- FINAL / R1 / R2 / R3 / BLIND：各 15 份种子归档（5 方法 × 3 种子）。
- 英雄级语料 8 变体：`reports/research_lab_v3_rework/`（A01 carrier，同协议）。
- 机器可读汇总：`reports/research_lab_v3_summary.json` / `.md`。
- 结果与判定：[V3 结果报告](RESEARCH_LAB_V3_RESULTS.md)。
