# 预注册协议：鲁棒目标与超参敏感性（2026-11-20）

> 状态：**预注册完成，尚未运行**。
> 对应「跨赛事分布鲁棒 BP 决策学习」缺口④：此前 GroupDRO 只用了 η=0.05、
> CVaR 只用 α=0.10，协议 §8 的敏感性扫描从未执行；一个超参点的负结果不足以排除机制。

## 1. 固定条件

- 浅层 `DraftPolicy` 回放实验骨架 `scripts/experiment_group_dro.py`（不依赖 selector 缓存），
  R 协议 5 cutoff、F 协议 6 折、seed 42、steps=2500、batch=128。
- 臂：ERM、GroupDRO、CVaR、GroupBalance（与首轮一致）。
- 主指标与判定规则沿用 [docs/group_dro_protocol.md](group_dro_protocol.md)：
  worst-group Top-3 配对差 ≥4/5 折为正且聚类 bootstrap 95% CI 下界 >0，
  overall 下降 ≤1pp 为护栏。

## 2. 扫描网格（运行前写定）

| 参数 | 取值 |
|---|---|
| GroupDRO η | {0.01, 0.05, 0.10} |
| CVaR α | {0.05, 0.10, 0.20} |

- 每个取值在 **R 全部 5 折**上跑，不与 F 交叉；F 只在 R 出现正向时才补跑。
- 扫描是**敏感性分析**，不是模型选择：任何参数点的结果都不用于「择优后宣称有效」；
  若某点通过而默认值不通过，记为 `SENSITIVE_POSITIVE`，必须在 F 与新 seed 复核后才能改变结论。
- 多重比较：6 个额外点，报告时标注未做 Bonferroni 校正，因此边缘 CI 一律不采信。

## 3. 机制补充（同轮但独立判定）

- 增加一臂 `BalancedSampling`：训练 batch 内按赛事逆频率**重采样**而非加权
  （与 GroupBalance 的数学期望相同，用于检验优化器层面的差异）。
- 该臂只作探索性对照，**不进主判定**。

## 4. 边界

1. 不重算 selector 缓存；本轮只在浅层策略上回答「目标函数超参是否改变结论」。
2. 不引入新的组定义（缺口③）或新数据（缺口⑦）。
3. 结果不能解释为胜率或部署收益。

## 5. 复现

```bash
for eta in 0.01 0.05 0.10; do
  .venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py --protocol R \
    --arms GroupDRO --seeds 42 --eta $eta --steps 2500 \
    --report reports/dro_eta_${eta}.json
done
for alpha in 0.05 0.10 0.20; do
  .venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py --protocol R \
    --arms CVaR --seeds 42 --alpha $alpha --steps 2500 \
    --report reports/dro_alpha_${alpha}.json
done
```
