# KPL BP Agent v6：序列模型 + Pairwise Ranking

> v6 在 v5 滚动序列模型上加了 **pairwise ranking loss**：  
> 让实际职业动作的 logit 高于模型自己采样的负例。  
> 2026 H2 留出：PPO + 序列 **Top-1 20.82% / Top-3 38.01%**。

---

## 1. 方法

### 1.1 基础

- 训练截止 2026-06-30，H2 完全留出；
- 滚动序列 BC（v5）作为初始化；
- 英雄先验表同样截止 2026-07-01；
- 序列 Transformer：d_model=48，4 heads，2 layers。

### 1.2 Ranking loss

普通 BC 只最大化实际动作的概率；ranking loss 直接约束“实际动作 > 负例”：

```text
L = CE(actual) + λ * (-log sigmoid(score(actual) - score(negative)))
```

- 负例从当前策略的合法分布中采样（on-policy hard negative）；
- λ = 0.2；
- 在 v5 checkpoint 上 fine-tune 6 epochs。

它相当于一个**不需要人工标注的弱偏好学习**：职业动作是正例，模型自己的高概率错误是负例。

---

## 2. 2026 H2 留出

| 指标 | v5 滚动序列 | **v6 + ranking** |
|---|---:|---:|
| Top-1 | 19.22% | **19.80%** |
| Top-3 | 33.39% | **36.13%** |
| Pick Top-1 | 16.74% | **17.71%** |
| Pick Top-3 | 31.12% | **34.07%** |
| Pick1 Top-3 | 38.54% | **40.87%** |
| Pick2 Top-3 | 19.99% | **23.87%** |
| Ban Top-3 | 35.66% | **38.18%** |
| Log loss | 3.536 | **3.428** |

PPO + 序列融合：

| 指标 | PPO + MLP BC | **PPO + v6 序列** |
|---|---:|---:|
| Top-1 | 13.36% | **20.82%** |
| Top-3 | 24.84% | **38.01%** |
| Log loss（T=0.85） | 4.375 | **3.389** |
| MRR | 0.2397 | **0.3450** |

阶段权重：Ban1=0.9、Pick1=0.9、Ban2=1.0、Pick2=0.6（序列占比）。

---

## 3. 序列 PPO 的负结果

也试了真正的序列 PPO（从 v5 初始化，BC KL 锚）：

| 设置 | 纯序列 H2 Top-3 | PPO+序列 H2 Top-3 | 结论 |
|---|---:|---:|---|
| BC KL=1.0，30 updates | 33.66% | 36.51% | 几乎不动，仍等于 BC |
| BC KL=0.1，60 updates | 31.28% | 34.31% | 明显退化 |

覆盖/价值也没有提升（约 0.78–0.80）。结论：在当前弱裁判/价值奖励下，**序列 PPO 不是有效增量**；ranking loss 这种不依赖裁判的偏好信号更有效。

---

## 4. 页面

```bash
python scripts/draft_server.py --port 8787
# http://127.0.0.1:8787
```

页面默认加载 v6：

- 单局 / BO7；
- 序列前缀从当前局面重建；
- 英雄先验表来自 `runs/agent_kpl_v6_rank/hero_meta.npz`；
- 概率按 T=0.85 校准。

---

## 5. 复现

```bash
# v5 滚动序列（如尚未训练）
python scripts/train_bc_seq.py --test-start 2026-07-01 \
  --epochs 10 --d-model 48 --layers 2 --heads 4 --batch-size 32 \
  --out runs/bc_seq_roll

# v6 ranking fine-tune
python scripts/train_bc_seq.py \
  --init runs/agent_kpl_v5_seq/policy_seq.pt --test-start 2026-07-01 \
  --epochs 6 --d-model 48 --layers 2 --heads 4 --batch-size 32 \
  --rank-coef 0.2 --out runs/bc_seq_rank

# H1 调参 / H2 留出
python scripts/evaluate_seq_blend.py \
  --seq runs/bc_seq_rank/policy_seq.pt --table-cutoff 2026-07-01 \
  --out reports/seq_blend_rank.json
```

---

## 6. 文件

| 文件 | 内容 |
|---|---|
| `runs/agent_kpl_v6_rank/agent.json` | 配置与指标 |
| `runs/agent_kpl_v6_rank/policy_seq.pt` | v6 序列模型 |
| `runs/agent_kpl_v6_rank/hero_meta.npz` | H1 截止的英雄先验 |
| `reports/bc_seq_rank_metrics.json` | ranking 序列 BC 评估 |
| `reports/seq_blend_rank.json` | H1/H2 融合评估 |
| `runs/seq_ppo_v1` / `v2` | 序列 PPO 负结果 checkpoint |

---

## 7. 边界

- H2 11,980 个决策，Top-3 的 95% CI 约 ±0.9 个点。
- 这是专家一致性，不是真实比赛胜率。
- Ranking 的负例来自模型自身，不是教练偏好；它提升 Top-k，但不等于“教练更满意”。
- `freeze_agent.py` / `score_shadow.py` 仍用 MLP BC 融合；序列运行时尚未写入 sealed/回放。
