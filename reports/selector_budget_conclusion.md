# 缺口⑤重做结论：selector 训练预算（2026-11-20）

> 预注册：[docs/selector_budget_prereg.md](../docs/selector_budget_prereg.md)
> 数据：[reports/selector_budget_1000.json](selector_budget_1000.json)

## 1. 做了什么

原 selector 头部只训练 250 step（LOTO 协议预算）。为排除「GroupBalance 需要更长训练才见效」，
用完全相同的 R 5 cutoff、双 seed、batch 256 把预算提升到 **1000 step**
（`val_every=100`、`patience=240`，早停窗口占比与 250-step 相同）。

## 2. 结果（GroupBalance − ERM）

| 预算 | worst-group Top-3 Δ [95% CI] | 正折 |
|---|---:|---:|
| 250 step（原） | −0.08pp [−0.32, +0.06] | 3/5 |
| 1000 step | +0.03pp [−0.17, +0.21] | 3/5 |

1000-step 仍为 `no_evidence`：主指标的点估计几乎为 0，CI 跨 0，正折数不变。
更重要的是，250-step 时 GroupBalance 的 listwise NLL 已在 5/5 折更差；
更长预算没有修复它（各折 best_nll 依然相互接近或更差）。

## 3. 怎么读

- 零结果不是「训练不够早停太早」造成的：4 倍预算后效应量仍 <0.1pp。
- 这也说明 selector 头部对赛事再平衡的不敏感性是架构层面的（候选与 logits 冻结、权重只作用于
  排序损失），而不是优化未收敛。
- 与缺口②合起来看：换干预位置（base）或加预算都不改变结论。

## 4. 决策

不改部署，关闭「加训练预算」这条补救路径。仍是教练动作一致率，不是胜率。

## 5. 复现

```bash
.venv_llm\Scripts\python.exe -I scripts/experiment_selector_group_balance.py \
  --protocol R --seeds 42 43 --steps 1000 --val-every 100 --patience 240 \
  --report reports/selector_budget_1000.json
```
