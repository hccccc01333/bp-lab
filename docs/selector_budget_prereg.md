# 预注册协议：selector 训练预算敏感性（2026-11-20）

> 状态：**预注册完成，尚未运行**。对应缺口⑤：此前头部训练固定 250 step（LOTO 协议预算），
> 若 GroupBalance 需要更长时间才能体现，250 step 的零结果可能是预算 artifact。

## 1. 设计

- 平台与 v29np selector、R 协议 5 cutoff、双 seed 42/43、batch 256 全部不变。
- 预算臂：`steps ∈ {250, 1000}`；`val_every=25`（1000 step 时用 100），
  `patience` 按比例调整为 60 / 240，保证早停窗口占总预算比例一致。
- 两臂 ERM / GroupBalance；主指标 worst-group Top-3；判定规则同
  [docs/selector_group_balance_protocol.md](selector_group_balance_protocol.md)。
- 250-step 结果直接复用已有 `reports/selector_group_balance_results.json`，不重跑。

## 2. 判定与边界

1. 若 1000-step 的 GroupBalance−ERM 通过预注册规则而 250-step 不通过，记 `BUDGET_SENSITIVE`，
   必须在 F 协议与 seed 44/45 上复核后才改变结论；不得直接宣称有效。
2. 两个预算独立判定，不做跨预算择优。
3. proper scores（NLL/Brier）同轮记录，作为「更长训练是否改善分布质量」的辅助。
4. 本轮不改数据、不改组定义、不改目标函数；仍是教练一致率，不是胜率。

## 3. 复现

```bash
.venv_llm\\Scripts\\python.exe -I scripts/experiment_selector_group_balance.py \
  --protocol R --seeds 42 43 --steps 1000 --val-every 100 --patience 240 \
  --report reports/selector_budget_1000.json
```
