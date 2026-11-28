# 跨赛事分布鲁棒 BP 决策学习：七个证据缺口的逐项重做（2026-11-20）

> 项目需求：「挨个重新做」。每一项的协议都在运行前写入 `docs/` 预注册，
> 判定阈值不因结果放宽；配对差 + cutoff/赛事级聚类 bootstrap（5,000 次，seed 0）。
> **所有指标都是教练动作模仿一致率 / 概率质量，不是胜率、不是部署效用。**

## 总览

| # | 缺口 | 做法 | 结论 |
|---|---|---|---|
| ① | 评价依据不够硬 | 预注册加入 listwise NLL / Brier / ECE，并复算结果裁判闸门 | `METRIC_DIVERGENCE`：Top-3 无增益，但 NLL +0.37、Brier +0.10 均 5/5 折更差 |
| ② | 干预位置太靠后 | 用 `--group-balance` 重训 base，只重算 logits12，selector 头部固定 ERM | `no_evidence`；overall −0.54pp，NLL +1.07（5/5 更差） |
| ③ | 组定义只有赛事 | patch / 赛事×patch / BO / 赛事×BO 四种替代口径 | 五种口径全部 `no_evidence`，BO 口径 worst −0.60pp |
| ④ | 超参只测一个点 | η∈{0.01,0.05,0.10}、α∈{0.05,0.10,0.20} + BalancedSampling | CVaR 全网格更差；GroupDRO 只在 η≤0.05 边缘正；BalancedSampling 单 seed 正但 seed43/F 复核失败（`SEED_FRAGILE`） |
| ⑤ | 训练预算太小 | selector 250 → 1000 step | `no_evidence`，worst +0.03pp [−0.17,+0.21] |
| ⑥ | seed 数太少 | selector 补 44/45，合并 4 seed（浅层平台仅部分完成） | selector `no_evidence`，R −0.12pp [−0.38,+0.08]、F −0.02pp [−0.11,+0.07] |
| ⑦ | 数据范围太窄 | 加入 20240003/20240004 两个五 Ban 赛事（+461 局） | `no_evidence`；seed42 R CI 正但仅 3/5 折，seed43/F CI 跨 0 |

## 逐项要点

### ① 评价依据
仪器闸门复算为 AUC 0.8087 [0.7274, 0.8939]，n=278，与既有报告完全一致（PASS）。
但它只证明结果标签有信号，本数据集不含两臂模型，不能评价 GroupBalance；
盲评卷 40 题仍 0 份作答，不能伪造专家「应然」判定。
严格适当评分规则显示 GroupBalance 的概率质量在 5/5 折一致退化——
**原「无证据」不是指标不敏感，而是换硬指标后变成温和负向证据**。
详见 [eval_battery_conclusion.md](eval_battery_conclusion.md)。

### ② 干预位置
把逆频率加权前移到 base 策略训练（seed 42/43 两臂重训），只重算 `logits12`，
其余冻结件不动；selector 头部固定 ERM。G−E 的 worst −0.13pp、overall −0.54pp，
NLL +1.07 / Brier +0.20 均 5/5 更差。机制前移不能救活。
本机缺 `prematch_games_raw.jsonl`，两臂都不是部署 v12 同配置，只回答机制问题。
详见 [upstream_base_conclusion.md](upstream_base_conclusion.md)。

### ③ 组定义
四种替代鲁棒单元全部无正向；按 BO 分组时 worst −0.60pp [−0.88,−0.32]，
说明「最差组是小赛事噪声」不能解释原结果。
详见 [group_units_conclusion.md](group_units_conclusion.md)。

### ④ 机制与超参
CVaR 在 α 全网格上 −5.4 ~ −6.7pp，不是单点失误；
GroupDRO 正向只在 η≤0.05 且未过多重比较校正；
唯一探索性正向 BalancedSampling（重采样而非加权）在 R seed42 为 +1.66pp [+0.63,+2.70]，
但 R seed43 只有 +0.69pp [−0.65,+2.32]、F seed42 只有 +1.73pp [−0.55,+4.53]，
按预注册的 `SEED_FRAGILE` 条款不得据此改变结论。
详见 [robust_objectives_conclusion.md](robust_objectives_conclusion.md)。

### ⑤ 预算
4 倍预算把 worst 从 −0.08pp 抬到 +0.03pp，但 CI 仍跨 0、正折数不变；
不是优化未收敛的问题。详见 [selector_budget_conclusion.md](selector_budget_conclusion.md)。

### ⑥ 功效
4 seed 合并后 R/F 主指标都跨 0，且新增 seed 的方差不小（R CI 上界反而略宽）。
因此只能给出有界负结果，不能说「充分证明没用」。
详见 [four_seed_conclusion.md](four_seed_conclusion.md)。

### ⑦ 数据范围
扩展两个早期五 Ban 赛事后点估计略升（seed42 R +1.22pp），但符号折数不足、其他复核不通过；
非 5-Ban 局需要改 BP 规则，不在本轮覆盖。详见 [extended_data_conclusion.md](extended_data_conclusion.md)。

## 对用户质疑的最终回答

> 「你确定这个已经是做到深度很深了，充分证明没有用了？」

- **不充分。** 我们证明的是有界、窄协议下的负结果，不是普遍无效性。缺口④的
  BalancedSampling 说明「怎么再平衡」仍有未探索空间；本轮没有跑 selector 上的重采样臂，
  也没有真实胜负 / 人工应然标签。
- **但七项重做把「没做到位」的大部分借口关掉了**：评价指标、干预位置、分组口径、
  超参、预算、seed、数据范围都被单独压实，没有一项翻盘；其中更硬的指标还给出一致负向。
- 因此更正后的表述是：
  **「在当前数据、当前教练动作模仿协议、当前 selector/base 架构与三组漂移单元下，
  赛事重加权没有可检出的增益；在严格适当评分规则上还有温和但一致的质量代价。
  是否对真实胜率有效仍未判定。」**
- 部署不动；若要继续，下一步必须先把判定依据换成真实胜负或人工标签
  （需重跑推理并用已验证裁判打分 / 补做盲评），并在 selector 上预注册验证 BalancedSampling。

## 预注册与产物索引

- `docs/offline_eval_battery_prereg.md` → `reports/eval_battery_conclusion.md`
- `docs/upstream_base_intervention_prereg.md` → `reports/upstream_base_conclusion.md`
- `docs/group_units_prereg.md` → `reports/group_units_conclusion.md`
- `docs/robust_objectives_sensitivity_prereg.md` → `reports/robust_objectives_conclusion.md`
- `docs/selector_budget_prereg.md` → `reports/selector_budget_conclusion.md`
- `docs/four_seed_power_prereg.md` → `reports/four_seed_conclusion.md`
- `docs/extended_data_scope_prereg.md` → `reports/extended_data_conclusion.md`
