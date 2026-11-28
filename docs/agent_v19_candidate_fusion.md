# v19：v9/v12 候选生成融合（负结果）

> 目标：不再对候选打分，而是扩大候选生成：把 rolling v9 和 rolling v12 的
> 排序融合，或按阶段选择更合适的模型。两者错误不完全相同，union 覆盖率确实
> 更高，但没有任何简单融合/选择规则能转化为 Top-1/Top-3。

---

## 1. 设置

- 只用 2026-10 之前训练的 rolling 模型：
  - v9：`bc_seq_v9a42` + `bc_seq_v9a43`；
  - v12：`bc_seq_v12a42` + `bc_seq_v12a43`；
- v12 加当前最优 prior（关系 pick/ban2 + 91m meta）；
- 9 月调融合权重/阶段选择，10 月 3,300 决策评估一次；
- 融合方式：每行合法英雄 z-score 后 `w * v12 + (1-w) * v9`。

## 2. 结果（2026-10，3,300 决策）

| 方案 | Top-1 | Top-3 |
|---|---:|---:|
| v12 + prior | **24.97%** | **44.36%** |
| v9 | 24.00% | 41.58% |
| 融合（9 月最优 w=1.0） | 24.97% | 44.36% |
| 阶段选择（ban1=v9，其余=v12） | 24.70% | 43.64% |

- 融合权重在 9 月直接选到 **w=1.0**，即纯 v12，没有互补增益；
- 阶段选择在 10 月反而 **-0.73pp Top-3**，配对 CI `[-1.18, -0.30]pp`；
- v9 只在首 Ban 的 9 月指标略好，10 月没有复现。

## 3. Union 覆盖

| 候选集 | Top-3 覆盖 | Top-5 覆盖 |
|---|---:|---:|
| v12 | 44.36% | 56.48% |
| v9 | 41.58% | 52.39% |
| **union** | **48.76%** | **60.88%** |

union 确实把 Top-5 覆盖提高 **+4.4pp**，但当前没有可靠的 selector 把新增候选
转化为最终 Top-1/Top-3；value rerank 已经在 v18 证明不能做这个 selector。

## 4. 结论

- **不部署 v9/v12 融合或阶段选择**；
- 候选生成的上限（union coverage）比当前 v12 高，但缺少能把 coverage 转成
  precision 的 selector；
- 下一步若继续，需要 **真正的 simulator/MCTS**，或者训练一个直接预测
  `P(expert action | state, candidate)` 的 listwise selector（属于行为模型，
  要单独做防泄漏/防模仿评估）；单纯融合 logits 已经到边界。

## 5. 复现

```bash
python scripts/evaluate_candidate_fusion.py \
  --out reports/candidate_fusion.json
```
