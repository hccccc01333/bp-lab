# KPL BP Agent v9：Hard-Negative Ranking

> v9 不改网络结构，只改 ranking 的负例采样：从“按模型分布随机采样”改成“从模型当前 Top-10 里取负例”。  
> 10 月留出：**Top-1 24.36% / Top-3 42.12%**，比 v8 的 23.94% / 41.30% 高 **+0.82pp**。

---

## 1. 方法

v8 的 pairwise ranking loss 是：

```text
L = CE(expert) + λ * (-log sigmoid(score(expert) - score(negative)))
```

但负例从当前策略的完整 softmax 里采样，绝大多数是明显错误的英雄，模型很容易区分，学不到“专家动作 vs 次优动作”的边界。

v9 改为 hard negative：

```text
negative ~ Uniform(model Top-10, excluding expert)
```

- 负例来自模型当前最自信的 10 个合法英雄；
- 仍然只优化 pairwise margin，不引入额外监督；
- λ=0.2，2 个 seed（42/43），从 v8-oct checkpoint 微调；
- 训练截止 2026-09-30，10 月完全留出。

---

## 2. 10 月留出

| 指标 | v8 双模型 | **v9 双模型** |
|---|---:|---:|
| 纯序列 Top-1 | 22.85% | **24.00%** |
| 纯序列 Top-3 | 40.73% | **41.58%** |
| 页面融合 Top-1 | 23.94% | **24.36%** |
| 页面融合 Top-3 | 41.30% | **42.12%** |

分阶段（页面融合）：

| 阶段 | Top-1 | Top-3 |
|---|---:|---:|
| 首轮 Ban | 45.91% | 63.94% |
| 首轮 Pick | 25.15% | 42.22% |
| 二轮 Ban | 13.94% | **31.82%** |
| 二轮 Pick | 17.27% | **35.61%** |
| Pick 总体 | 22.00% | 39.58% |
| Ban 总体 | 26.73% | 44.67% |

二轮 Ban 从 v8 的 29.90% 提升到 **31.82%**，二轮 Pick 从 34.39% 提升到 **35.61%**——正是之前最弱的两段。

---

## 3. 试过但没采纳

- **Recency weighting（半衰期 120 天）**：验证 loss 从 2.769 变差到 2.802，停掉，不采纳。
- **Camp 2000-2500 ban prior**：在 v8 上 +0.73pp（CI 刚过 0），在 v9a 上只 +0.33pp 且 CI 跨 0；和 v9 的 hard negative 信息重叠，不采纳。
- **更多 seed**：边际收益接近零，仍用双 seed。

---

## 4. 全量部署

用 v9-oct 的 seed42/43 继续在 **2024-10-01 – 2026-10-27 全量数据** 上微调 1 epoch，产出：

```text
runs/agent_kpl_v9_final/
  policy_seq.pt       # seed 42
  policy_seq_s43.pt   # seed 43
  hero_meta.npz       # 全量 5-ban 数据
  policy_ppo.pt       # 与 v7/v8 相同
  agent.json
```

页面和冻结器默认已切到 v9：

```bash
python scripts/draft_server.py --port 8787
# http://127.0.0.1:8787
```

**注意**：全量模型把 10 月纳入训练，因此它没有 10 月之后的干净留出；42.12% 是滚动 v9 模型的验证指标，不是全量模型的 in-sample 指标。

---

## 5. 复现

```bash
# v9 seed 42
python scripts/train_bc_seq.py --test-start 2026-10-01 \
  --epochs 4 --patience 2 --lr 2e-4 --batch-size 16 \
  --d-model 48 --heads 4 --layers 2 --rank-coef 0.2 --hard-neg-k 10 \
  --seed 42 --init runs/bc_seq_oct42/policy_seq.pt \
  --out runs/bc_seq_v9a42 --report reports/bc_seq_v9a42.json

# v9 seed 43
python scripts/train_bc_seq.py --test-start 2026-10-01 \
  --epochs 4 --patience 2 --lr 2e-4 --batch-size 16 \
  --d-model 48 --heads 4 --layers 2 --rank-coef 0.2 --hard-neg-k 10 \
  --seed 43 --init runs/bc_seq_oct43/policy_seq.pt \
  --out runs/bc_seq_v9a43 --report reports/bc_seq_v9a43.json

# 10 月对比
python scripts/evaluate_oct_holdout.py \
  --new-dir runs/bc_seq_v9a42 \
  --new-seq2 runs/bc_seq_v9a43/policy_seq.pt \
  --out reports/oct_v9a_ensemble.json
```

---

## 6. 边界

- 10 月只有 3,300 个决策，+0.82pp 的绝对量不大；需要 11 月 forward test 复核。
- 这是专家动作一致性，不是比赛胜率。
- Hard negative 的收益主要来自二轮 Ban/Pick；首轮 Ban 反而略降（64.39%→63.94%），属于权重取舍。
- 全量 v9 不能再用 10 月做干净评估。
