# 缺口④重做结论：鲁棒目标与超参敏感性（2026-11-20）

> 预注册：[docs/robust_objectives_sensitivity_prereg.md](../docs/robust_objectives_sensitivity_prereg.md)
> 对比：[reports/robust_objectives_comparison.md](robust_objectives_comparison.md)

## 1. 做了什么

首轮只测了 GroupDRO η=0.05 与 CVaR α=0.10。本轮在浅层 `DraftPolicy` 回放实验的
R 协议 5 cutoff 上扫描 η∈{0.01,0.05,0.10}、α∈{0.05,0.10,0.20}，
并新增探索臂 `BalancedSampling`（按赛事逆频率重采样，而非静态加权）。

## 2. 结果（vs 同一 fold 的 ERM，worst-group Top-3 配对差）

| 配置 | Δ [95% CI] | 正折 |
|---|---:|---:|
| GroupDRO η=0.01 | +0.81pp [+0.07, +1.55] | 3/5 |
| GroupDRO η=0.05（基线） | +1.51pp [+0.09, +3.33] | 4/5 |
| GroupDRO η=0.10 | +0.24pp [−0.62, +0.85] | 4/5 |
| CVaR α=0.05 | −5.40pp [−6.76, −4.08] | 0/5 |
| CVaR α=0.10（基线） | −6.70pp [−9.84, −4.21] | 0/5 |
| CVaR α=0.20 | −5.48pp [−5.99, −4.98] | 0/5 |
| BalancedSampling（探索） | **+1.66pp [+0.63, +2.70]** | **5/5** |

CVaR 在整个 α 网格上都稳定大幅变差，不是超参选错。GroupDRO 的正向只在 η≤0.05 出现，
且随 η 增大消失；多重比较未校正，不能择优宣称有效。

## 3. BalancedSampling 的即时复核（预注册要求）

| 复核 | worst Δ [95% CI] | 正折 |
|---|---:|---:|
| R seed42（上表） | +1.66pp [+0.63, +2.70] | 5/5 |
| R seed43 | +0.69pp [−0.65, +2.32] | 3/5 |
| F seed42 | +1.73pp [−0.55, +4.53] | 3/6 |

seed43 与 F 都不满足预注册规则，因此按预注册的 `SEED_FRAGILE` 条款处理：
**不得**据此改变结论。这个探索臂提示「重采样可能比重加权更稳」，
但证据目前只在一个 seed 的 R 协议上成立，需要在 selector 上另行预注册验证。

## 4. 决策

缺口④的答案：GroupDRO 的零结果在 selector 上不是 η 单点造成的；
CVaR 在全部 α 上都更差；唯一正向信号（BalancedSampling）未通过 seed/F 复核。
不改部署，不把探索臂写成有效结论。仍是教练动作一致率，不是胜率。

## 5. 复现

```bash
# 见 docs/robust_objectives_sensitivity_prereg.md §5；复核：
.venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py --protocol F \
  --arms ERM BalancedSampling --seeds 42 --steps 2500 \
  --report reports/dro_balanced_sampling_F.json
.venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py --protocol R \
  --arms ERM BalancedSampling --seeds 43 --steps 2500 \
  --report reports/dro_balanced_sampling_s43.json
```
