# Group DRO 跨赛事泛化实验：结果报告

> 预注册协议：[docs/group_dro_protocol.md](../docs/group_dro_protocol.md)；生成于 2026-11-20 01:07:43；耗时 ?s。

**预注册判定规则**：Keep a robust arm only if it improves worst-group Top-3 in ≥4/5 rolling cutoffs with a tournament/cutoff-cluster bootstrap 95% CI lower bound > 0, and does not reduce overall Top-3 by more than 1pp. 指标是教练动作模仿精度，不是胜率。

## 1. 配置

| 项 | 值 |
|---|---|
| protocol | `R` |
| arms | `['ERM', 'GroupDRO', 'CVaR', 'GroupBalance']` |
| seeds | `[42]` |
| steps | `2500` |
| val_every | `100` |
| patience | `400` |
| batch_size | `128` |
| lr | `0.001` |
| eta | `0.05` |
| alpha | `0.1` |
| hidden | `64` |
| dropout | `0.1` |

## 2. 数据

- 决策数 58,280；系列赛 714；英雄 124。
- 回放丢弃：{'short_bans': 5, 'hero_not_in_table': 1, 'illegal_or_global_bp': 18}

| 赛事 | 局数 |
|---|---:|
| 20250001 25 春季赛 | 572 |
| 20250002 25 夏季赛 | 558 |
| 20250003 25 年总 | 233 |
| 20250004 25 冬季杯 | 168 |
| 20260001 26 春季赛 | 569 |
| 20260002 26 挑战者杯 | 182 |
| 20260003 26 夏季赛 | 555 |
| 20260004 26 年总 | 165 |

## 3. 主协议 R：滚动起点 + 累积测试

| 折 | n_train | n_test | 测试组 | 臂 | overall Top-3 | worst-group Top-3 | best step |
|---|---:|---:|---|---|---:|---:|---:|
| R_2025-09-01 | 19,960 | 35,860 | 7 | ERM | 20.54 | 16.67 (20260004) | — |
| R_2025-09-01 | 19,960 | 35,860 | 7 | GroupDRO | 20.63 | 16.97 (20260004) | — |
| R_2025-09-01 | 19,960 | 35,860 | 7 | CVaR | 13.27 | 11.18 (20260002) | — |
| R_2025-09-01 | 19,960 | 35,860 | 7 | GroupBalance | 20.76 | 17.00 (20260004) | — |
| R_2026-01-01 | 27,080 | 28,480 | 5 | ERM | 22.27 | 19.12 (20260004) | — |
| R_2026-01-01 | 27,080 | 28,480 | 5 | GroupDRO | 21.76 | 18.45 (20260004) | — |
| R_2026-01-01 | 27,080 | 28,480 | 5 | CVaR | 17.27 | 15.82 (20260003) | — |
| R_2026-01-01 | 27,080 | 28,480 | 5 | GroupBalance | 22.63 | 19.70 (20260004) | — |
| R_2026-04-01 | 36,360 | 17,580 | 4 | ERM | 22.41 | 20.98 (20260004) | — |
| R_2026-04-01 | 36,360 | 17,580 | 4 | GroupDRO | 23.32 | 22.55 (20260004) | — |
| R_2026-04-01 | 36,360 | 17,580 | 4 | CVaR | 18.29 | 17.12 (20260004) | — |
| R_2026-04-01 | 36,360 | 17,580 | 4 | GroupBalance | 24.44 | 23.71 (20260003) | — |
| R_2026-06-01 | 39,720 | 14,200 | 2 | ERM | 21.93 | 21.20 (20260004) | — |
| R_2026-06-01 | 39,720 | 14,200 | 2 | GroupDRO | 23.87 | 23.30 (20260004) | — |
| R_2026-06-01 | 39,720 | 14,200 | 2 | CVaR | 13.69 | 12.33 (20260004) | — |
| R_2026-06-01 | 39,720 | 14,200 | 2 | GroupBalance | 23.82 | 23.74 (20260004) | — |
| R_2026-08-01 | 46,780 | 6,380 | 2 | ERM | 24.20 | 23.85 (20260003) | — |
| R_2026-08-01 | 46,780 | 6,380 | 2 | GroupDRO | 25.74 | 25.13 (20260003) | — |
| R_2026-08-01 | 46,780 | 6,380 | 2 | CVaR | 11.29 | 11.07 (20260003) | — |
| R_2026-08-01 | 46,780 | 6,380 | 2 | GroupBalance | 25.67 | 25.26 (20260003) | — |

## 4. 配对差值（相对 ERM，折级 cluster bootstrap 95% CI）

| 协议 | 臂 | 指标 | Δ [95% CI] |
|---|---|---|---|
| R | CVaR | worst | -6.86pp [-10.21, -3.96] (0/5) |
| R | CVaR | overall | -7.51pp [-10.22, -5.10] (0/5) |
| R | CVaR | mean_group | -7.90pp [-10.44, -5.71] (0/5) |
| R | GroupBalance | worst | +1.52pp [+0.65, +2.39] (5/5) |
| R | GroupBalance | overall | +1.20pp [+0.53, +1.86] (5/5) |
| R | GroupBalance | mean_group | +1.11pp [+0.45, +1.76] (5/5) |
| R | GroupDRO | worst | +0.92pp [-0.03, +1.72] (4/5) |
| R | GroupDRO | overall | +0.79pp [+0.02, +1.57] (4/5) |
| R | GroupDRO | mean_group | +0.67pp [-0.15, +1.49] (4/5) |
| R | ERM | worst（绝对基准） | 20.36 |

## 5. 判定

- **R**: `no_evidence` — worst Δ +0.92pp [-0.03, +1.72] (4/5)；overall Δ +0.79pp [+0.02, +1.57] (4/5)

> 当前数据下未观察到 Group DRO 的最差赛事增益；这不等于证明 DRO 无效。

## 6. 边界

1. Top-3 是教练动作一致率，不是胜率或策略强度；本实验不评价博弈收益。
2. 组标签只按赛事；版本 / BO 赛制交叉组未纳入，避免多重比较。
3. `DraftPolicy`（集合式浅模型）与部署 selector（序列 + 宽候选池）不同架构，结果不可直接平移。
4. R 协议的 test 是累积窗口，赛事差异与版本漂移在本轮不可分离。

## 7. 复现

```bash
.venv_llm\Scripts\python.exe -I scripts/experiment_group_dro.py --protocol both --seeds 42 \
  --steps 2500 --report reports/group_dro_results.json
.venv_llm\Scripts\python.exe -I scripts/report_group_dro.py reports/group_dro_results.json
```
