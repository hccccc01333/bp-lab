# 缺口⑦重做结论：扩展数据范围（2026-11-20）

> 预注册：[docs/extended_data_scope_prereg.md](../docs/extended_data_scope_prereg.md)

## 1. 做了什么

原实验只覆盖 8 个白名单 5-Ban 赛事。本轮在 `experiment_group_dro.py` 中加入
`--extended`，纳入 `games.parquet` 里另外两个五 Ban 赛事
（20240003 年总 235 局、20240004 冬季杯 226 局，共 461 局），
决策数从 58,280 → 67,400；R 5 cutoff 不变，F 从 6 折扩展为 8 折。

## 2. 结果（GroupBalance − ERM，worst-group Top-3）

| 运行 | Δ [95% CI] | 正折 |
|---|---:|---:|
| R seed42 | +1.22pp [+0.29, +2.15] | 3/5 |
| R seed43 | +0.41pp [−0.97, +1.79] | 3/5 |
| F seed42 | +0.21pp [−1.42, +1.83] | 5/8 |

seed42 的 R CI 下界略大于 0，但只有 3/5 折为正；seed43 与 F 的 CI 都跨 0。
按预注册规则（≥80% 折为正且 CI 下界 >0）判为 `no_evidence`。

## 3. 怎么读

- 扩展早期赛事后点估计小幅上升，但没有一个 seed/协议同时满足符号与显著性门槛；
  波动更像 seed/折噪声，而不是「老赛事里有效、新赛事里无效」的稳定结构。
- F 的 8 折里 5 折正但幅度极小，CI 宽，说明外推到新赛事时没有可靠增益。
- 非 5-Ban 局（8 步 BP）仍需改 `draft.py` 规则与重建整条流水线，本轮**不覆盖**。
  selector 缓存也没有重算，因此 selector 结论仍只针对原 8 赛事。

## 4. 决策

不改部署。「数据范围太窄」不能解释原零结果；在可用数据扩展下仍无稳健增益。
仍是教练动作一致率，不是胜率。

## 5. 复现

```bash
.venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py --protocol R \
  --extended --arms ERM GroupBalance --seeds 42 --steps 2500 \
  --report reports/group_dro_extended_s42.json
```
