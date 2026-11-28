# 预注册协议：扩展数据范围复核（2026-11-20）

> 状态：**预注册完成，尚未运行**。对应缺口⑦：现有实验只用 8 个白名单 5-Ban 赛事。
> 实测 `games.parquet` 中还有 20240003（2024 年总，235 局）与 20240004（2024 冬季杯，226 局）
> 两个五 Ban 赛事共 461 局，可直接纳入浅层策略实验；非 5-Ban 局涉及 8 步 BP 规则，
> 需要重建整条流水线，本轮**不纳入**。

## 1. 数据扩展

- 在 `experiment_group_dro.py` 的 `TOURNAMENTS` 中加入 `20240003`、`20240004`，
  数据过滤保持 `ban_count==5 & date >= 2024-10-01`。
- 白名单从 8 → 10；R 的 5 个 cutoff 不变；F 从 6 折扩展为 8 折
  （按赛事时间顺序前向链）。
- 注意：20240004 有部分决策 date < 2025-01-01（缓存里那 600 条），
  在浅层实验中允许纳入，因为数据直接从 parquet 重建，不读冻结 selector 缓存。

## 2. 臂与判定

- 臂 ERM / GroupBalance（首轮胜出者）；seed 42/43；steps=2500。
- 主指标：R 的 worst-group Top-3；规则与 [docs/group_dro_protocol.md](group_dro_protocol.md) 相同，
  折数门槛按新折数重新计算（≥80% 折为正）。
- F 作为外推复核，报告 overall 配对差与 CI，不进主判定。

## 3. 边界

1. 新赛事的时间早于原白名单，英雄表/meta 按 fold 从 train 重建，避免泄漏。
2. 不重算 selector 缓存；因此对 selector 的结论仍只覆盖原 8 赛事，必须明写。
3. 非 5-Ban / 4-Ban 旧赛事需要 8 步规则适配，属于另一轮工作，本轮不声称覆盖。
4. 仍是教练动作一致率，不是胜率。

## 4. 复现

```bash
.venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py \
  --protocol both --seeds 42 --steps 2500 \
  --report reports/group_dro_extended_s42.json
```
