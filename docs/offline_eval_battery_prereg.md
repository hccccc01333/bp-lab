# 预注册协议：超越 Top-3 的离线评价电池（2026-11-20）

> 状态：**预注册完成，尚未运行**。
> 这是「跨赛事分布鲁棒 BP 决策学习」缺口①的重做：此前只用教练动作 Top-3 一致率，
> 无法区分「教练一致但自信错误」与「分布质量退化」；本轮在同一批决策上加入
> **严格适当评分规则（proper scoring rules）**与**结果验证裁判的仪器自检**，
> 预注册后再看 ERM / GroupBalance 的配对差。

## 1. 问题与边界

- 原主指标 Top-3 是二值命中，对概率质量与校准不敏感；一个模型可以靠平坦分布撞中 Top-3。
- 本轮检验：在 R 协议的同一批决策、同一批模型上，GroupBalance 相对 ERM 是否在
  **listwise NLL / Brier / ECE** 上有与 Top-3 不同（尤其反向）的结论。
- 这些仍是**模仿分布质量**指标，不是胜负；仓库中唯一经真实胜负验证的裁判
  （真实终局阵容 AUC 0.809，[docs/search_credible_judge.md](search_credible_judge.md)）
  只用于**仪器闸门自检**，不用于宣称胜率。
- 不依赖新人工标注；没有评委答案就不做盲评判定。

## 2. 数据与模型（与上一轮逐字一致）

- 冻结 `runs/selector_loto_rows.pt` + `selector_loto_cache.pt`；v29np（wide + 分路构成、去玩家）；
  ban=`SetAttentionRanker`、pick=`MaskedMLP`；250 step、batch 256、val_every 25、patience 60、
  lr=wd=1e-3；seed 42/43。
- 两臂：ERM、GroupBalance（组 = tournament id，静态逆频率 `w_i=N/(G·n_g)`）。
- R 协议 5 个 cutoff，train<cutoff、val=train 末尾 10% 系列赛、test=累积 cutoff；
  系列赛不跨 split。

## 3. 新增指标（运行前写定）

对每个 test 决策、每个模型，用候选集内的 raw scores 计算：

1. **listwise NLL** = `−log softmax(scores)[expert_pos]`，仅专家在候选池内（`label>=0`）的行参与；
2. **Brier** = `Σ_k (p_k − 1[k=expert])²`，同样仅有效行；
3. **ECE**（期望校准误差）：按 `max_k p_k` 分 10 个等宽 bin，每个 bin 内
   `|mean(max p) − mean(1[top1正确])|`，按 bin 样本数加权；
4. 保留原 `top1 / overall(top3) / worst_group / mean_group` 作为对照。

每个 seed 报全量均值；多 seed 先按 seed 平均，再在**同一批决策**上做 GroupBalance − ERM 配对。

## 4. 判定

- 主判定仍是原协议的 worst-group Top-3 规则（≥4/5 正折且 CI 下界 >0，护栏总体下降 ≤1pp）。
- **新指标只作一致性检验**：若 NLL / Brier 的配对差与 Top-3 符号相反且 CI 下界跨 0，
  记为 `METRIC_DIVERGENCE`，并在结论中明示「Top-3 结论对指标选择敏感」；
  若三者同号且同为 `no_evidence`，记为 `CONSISTENT_NO_EVIDENCE`。
- ECE 只作描述（分 bin 在小样本上不稳），不进判定。
- 所有指标按 cutoff 聚类 bootstrap（5,000 次，seed 0），统计单位是切点，不是决策。

## 5. 仪器闸门（secondary，不进主判定）

用已落盘的 [reports/rollout_fidelity.json](../reports/rollout_fidelity.json) 复算
`judge(真实终局阵容) → actual_win` 的 AUC，要求 95% CI 下界 > 0.7。
已知 0.809 [0.727, 0.894]，若复算不一致则停止使用任何裁判类结论。
该数据不含本轮两臂模型，因此**不能**用它评价 GroupBalance；只证明「裁判本身有结果效度」。

## 6. 边界

1. NLL/Brier/ECE 仍是教练动作模仿质量，不是效用；不得写「胜率」「部署收益」。
2. 池子 as-of 泄漏对所有臂共享，绝对值只作背景，只看配对差。
3. 双 seed 不变；4 seed 复核属于缺口⑥，另行预注册。
4. 不新增阈值、不改 R 切分、不改超参。

## 7. 复现

```bash
.venv_llm\Scripts\python.exe -I scripts/experiment_selector_group_balance.py \
  --protocol R --seeds 42 43 --steps 250 \
  --report reports/selector_eval_battery_R.json
.venv_llm\Scripts\python.exe -I scripts/analyze_eval_battery.py \
  reports/selector_eval_battery_R.json --out reports/selector_eval_battery_R.md
```
