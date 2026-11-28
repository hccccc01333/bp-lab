# Group DRO 跨赛事泛化实验：结果报告

> 预注册协议：[docs/group_dro_protocol.md](../docs/group_dro_protocol.md)；生成于 2026-11-20 02:15:29；耗时 1036.9063034057617s。

**预注册判定规则**：Keep a robust arm only if it improves worst-group Top-3 in ≥4/5 rolling cutoffs with a tournament/cutoff-cluster bootstrap 95% CI lower bound > 0, and does not reduce overall Top-3 by more than 1pp. 指标是教练动作模仿精度，不是胜率。

## 1. 配置

| 项 | 值 |
|---|---|
| protocol | `F` |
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

## 3. 副协议 F：按赛事前向链

| 折 | n_train | n_test | 测试组 | 臂 | overall Top-3 | worst-group Top-3 | best step |
|---|---:|---:|---|---|---:|---:|---:|
| F_2 | 11,360 | 4,500 | 1 | ERM | 11.33 | 11.33 (20250003) | 100 |
| F_2 | 11,360 | 4,500 | 1 | GroupDRO | 18.67 | 18.67 (20250003) | 500 |
| F_2 | 11,360 | 4,500 | 1 | CVaR | 9.13 | 9.13 (20250003) | 200 |
| F_2 | 11,360 | 4,500 | 1 | GroupBalance | 11.33 | 11.33 (20250003) | 100 |
| F_3 | 22,520 | 2,880 | 1 | ERM | 20.35 | 20.35 (20250004) | 400 |
| F_3 | 22,520 | 2,880 | 1 | GroupDRO | 19.48 | 19.48 (20250004) | 300 |
| F_3 | 22,520 | 2,880 | 1 | CVaR | 3.99 | 3.99 (20250004) | 400 |
| F_3 | 22,520 | 2,880 | 1 | GroupBalance | 18.82 | 18.82 (20250004) | 300 |
| F_4 | 27,020 | 11,380 | 1 | ERM | 25.81 | 25.81 (20260001) | 1300 |
| F_4 | 27,020 | 11,380 | 1 | GroupDRO | 25.94 | 25.94 (20260001) | 1700 |
| F_4 | 27,020 | 11,380 | 1 | CVaR | 18.81 | 18.81 (20260001) | 1200 |
| F_4 | 27,020 | 11,380 | 1 | GroupBalance | 27.01 | 27.01 (20260001) | 1800 |
| F_5 | 29,900 | 2,800 | 1 | ERM | 24.32 | 24.32 (20260002) | 500 |
| F_5 | 29,900 | 2,800 | 1 | GroupDRO | 27.68 | 27.68 (20260002) | 1300 |
| F_5 | 29,900 | 2,800 | 1 | CVaR | 15.86 | 15.86 (20260002) | 500 |
| F_5 | 29,900 | 2,800 | 1 | GroupBalance | 22.39 | 22.39 (20260002) | 400 |
| F_6 | 41,280 | 10,900 | 1 | ERM | 25.17 | 25.17 (20260003) | 2200 |
| F_6 | 41,280 | 10,900 | 1 | GroupDRO | 24.16 | 24.16 (20260003) | 1400 |
| F_6 | 41,280 | 10,900 | 1 | CVaR | 16.14 | 16.14 (20260003) | 700 |
| F_6 | 41,280 | 10,900 | 1 | GroupBalance | 23.30 | 23.30 (20260003) | 600 |
| F_7 | 44,080 | 3,300 | 1 | ERM | 21.12 | 21.12 (20260004) | 300 |
| F_7 | 44,080 | 3,300 | 1 | GroupDRO | 25.06 | 25.06 (20260004) | 1200 |
| F_7 | 44,080 | 3,300 | 1 | CVaR | 16.27 | 16.27 (20260004) | 1100 |
| F_7 | 44,080 | 3,300 | 1 | GroupBalance | 24.58 | 24.58 (20260004) | 1200 |

## 4. 配对差值（相对 ERM，折级 cluster bootstrap 95% CI）

| 协议 | 臂 | 指标 | Δ [95% CI] |
|---|---|---|---|
| F | CVaR | worst | -7.98pp [-11.67, -4.76] (0/6) |
| F | CVaR | overall | -7.98pp [-11.67, -4.76] (0/6) |
| F | CVaR | mean_group | -7.98pp [-11.67, -4.76] (0/6) |
| F | GroupBalance | worst | -0.11pp [-1.52, +1.55] (2/6) |
| F | GroupBalance | overall | -0.11pp [-1.52, +1.55] (2/6) |
| F | GroupBalance | mean_group | -0.11pp [-1.52, +1.55] (2/6) |
| F | GroupDRO | worst | +2.15pp [-0.07, +4.74] (4/6) |
| F | GroupDRO | overall | +2.15pp [-0.07, +4.74] (4/6) |
| F | GroupDRO | mean_group | +2.15pp [-0.07, +4.74] (4/6) |
| F | ERM | worst（绝对基准） | 21.35 |

## 5. 判定

- **F**: `no_evidence` — worst Δ +2.15pp [-0.07, +4.74] (4/6)；overall Δ +2.15pp [-0.07, +4.74] (4/6)

> 有效折不足或实验未运行，本轮为 `inconclusive`，不得外推。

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
