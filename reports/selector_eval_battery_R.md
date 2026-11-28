# 超越 Top-3 的离线评价电池：结果

> 预注册：[docs/offline_eval_battery_prereg.md](../docs/offline_eval_battery_prereg.md)；数据：selector_eval_battery_R.json。所有指标为教练动作模仿质量，不是胜率。

## 1. 仪器闸门（结果验证裁判）

- 真实终局阵容裁判 AUC **0.809** [95% CI 0.727, 0.894]，n=278；原报告 0.809。闸门（下界 >0.7）：**PASS**。
- 该裁判只证明「结果标签有信号」；本数据集不含本轮两臂模型，不能用来评价 GroupBalance。

## 2. GroupBalance − ERM（R 5 折，双 seed，折级聚类 bootstrap）

| 指标 | Δ [95% CI] | 正折 |
|---|---:|---:|
| worst-group Top-3 | -0.16 [-0.37, +0.01] | 2/5 |
| overall Top-3 | -0.09 [-0.19, -0.01] | 1/5 |
| listwise NLL | +0.37 [+0.19, +0.54] | 5/5 |
| Brier | +0.10 [+0.05, +0.15] | 5/5 |
| ECE | +0.14 [-0.11, +0.45] | 3/5 |

> NLL / Brier 为负表示 GroupBalance 更好；Top-3 为正表示 GroupBalance 更好。

## 3. 判定

- **METRIC_DIVERGENCE**：主指标 worst-group Top-3 不满足预注册规则；listwise NLL 同向显著。
- ECE 只作描述，不进判定；绝对值受候选池 as-of 影响，只看配对差。
