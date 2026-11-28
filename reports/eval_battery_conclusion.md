# 缺口①重做结论：超越 Top-3 的离线评价电池（2026-11-20）

> 预注册：[docs/offline_eval_battery_prereg.md](../docs/offline_eval_battery_prereg.md)
> 结果：[reports/selector_eval_battery_R.md](selector_eval_battery_R.md)

## 1. 做了什么

在同一批 R 协议决策、同一批模型（ERM / GroupBalance，双 seed 42/43，v29np selector）上，
除原 Top-3 外预注册加入 listwise NLL、Brier、ECE 三个严格适当评分规则，
并复算唯一经真实胜负验证的裁判作为仪器闸门。全部规则运行前写定。

## 2. 仪器闸门（PASS）

真实终局阵容裁判对 `actual_win` 的 AUC 复算为 **0.8087 [0.7274, 0.8939]，n=278**，
与原报告 [reports/rollout_fidelity.json](rollout_fidelity.json) 完全一致（下界 >0.7）。
说明结果标签本身有信号；但该数据集不含本轮两臂模型，**不能**用它评价 GroupBalance。
真实人类盲评仍无答案落盘（40 题卷子已生成、0 份作答），本轮无法做专家「应然」判定。

## 3. GroupBalance − ERM（R 5 折，双 seed）

| 指标 | Δ [95% CI] | 正折 | 读法 |
|---|---:|---:|---|
| worst-group Top-3 | −0.16pp [−0.37, +0.01] | 2/5 | 原主指标：无增益 |
| overall Top-3 | −0.09pp [−0.19, −0.01] | 1/5 | 轻微更差 |
| listwise NLL | **+0.37 [+0.19, +0.54]** | **5/5** | 5/5 折一致更差 |
| Brier | **+0.10 [+0.05, +0.15]** | **5/5** | 5/5 折一致更差 |
| ECE | +0.14 [−0.11, +0.45] | 3/5 | 描述性，不进判定 |

NLL / Brier 为正表示 GroupBalance 的概率分布质量更差。判定为 `METRIC_DIVERGENCE`：
Top-3 近乎不变，但适当评分规则显示**一致的概率质量退化**。

## 4. 怎么读

- 原「无证据」结论**不是单纯因为指标不敏感**。在最差赛事 Top-3 上确实看不到差异，
  但换到对概率分布更敏感的指标后，GroupBalance 在 5/5 折上都更差且 CI 不含 0。
- 这是比「无效」更强的负向信号：按赛事逆频率加权的样本里，小赛事的教练标签本身可能更歧义，
  过度加权会把概率质量从高置信的正确动作上挪走；argmax/Top-3 因鲁棒而看不出来。
- 仍然是**教练动作模仿质量**，不是胜负。没有新人工标注，就不声称任何效用或胜率结论。
- ECE CI 跨 0，小样本分 bin 不稳，只作描述。

## 5. 决策

不改部署。缺口①的答案：评价依据确实可以做得比 Top-3 更硬，而且做得更硬之后结论是
「**无增益且有温和但一致的分布质量代价**」，而不是「只是测不出来」。
后续若要做效用判定，必须在同一批决策上跑模型推理并用结果验证裁判评分，
或补齐教练盲评答案；本轮没有伪造这一过程。

## 6. 复现

```bash
.venv_llm\Scripts\python.exe -I scripts/experiment_selector_group_balance.py \
  --protocol R --seeds 42 43 --steps 250 --report reports/selector_eval_battery_R.json
.venv_llm\Scripts\python.exe -I scripts/analyze_eval_battery.py \
  reports/selector_eval_battery_R.json --out reports/selector_eval_battery_R.md
```
