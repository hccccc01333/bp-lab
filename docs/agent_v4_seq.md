# KPL BP Agent v4：序列模型

> v4 用序列 Transformer 编码“本局之前的 Ban/Pick 顺序”，替代只看当前集合的 MLP 先验。  
> 结果：2026 H2 留出 **Top-1 13.39% / Top-3 26.49%**；完整 2026 描述性 **15.56% / 30.80%**。

---

## 1. 方法

### 1.1 序列编码

对每个决策点，取本局之前的所有动作：

```text
(hero_1, ban/pick, side, step) ... (hero_t, ban/pick, side, step)
```

用小型 Transformer（d_model=64，4 heads，2 layers）编码前缀；第一个 token 是可学习的 start token。上下文向量与当前英雄特征、全局特征一起打分：

```text
score(hero) = MLP(hero_embedding, hero_features, sequence_context, global_context)
```

相比集合 MLP，它能看到：

- 先手/后手顺序；
- 对手上一手选了什么；
- 同一路英雄的连续选择；
- Ban 阶段与 Pick 阶段的转换。

### 1.2 与 PPO 融合

序列 BC 单独已经很强，但 PPO 仍提供局势/价值信号。按阶段融合：

| 阶段 | 序列 BC 权重 | PPO 权重 |
|---|---:|---:|
| 首轮 Ban | 1.0 | 0.0 |
| 首轮 Pick | 0.9 | 0.1 |
| 二轮 Ban | 0.6 | 0.4 |
| 二轮 Pick | 0.4 | 0.6 |

权重在 **2026 H1** 上调，**H2** 留出测试；温度 T=1.45（H1 校准，不改变排序）。

---

## 2. 训练

| 项 | 数值 |
|---|---:|
| 训练对局（< 2026） | 1,987 局 / 490 系列赛 |
| 训练决策 | 35,040 |
| 验证决策 | 3,980 |
| 2026 H2 留出 | 11,980 |
| 完整 2026 | 28,600 |
| 模型 | d_model 64 / 4 heads / 2 layers |
| epochs | 15 + 10 fine-tune（验证集仍在改善） |

序列 BC 单独结果（2026 完整）：

| 指标 | 集合 MLP BC v3 | **序列 BC v4** |
|---|---:|---:|
| 总体 Top-1 | 13.23% | **14.43%** |
| 总体 Top-3 | 22.65% | **28.79%** |
| Pick Top-1 | 8.83% | **11.27%** |
| Pick Top-3 | 16.89% | **26.07%** |
| Pick1 Top-3 | 15.98% | **26.79%** |
| Pick2 Top-3 | 18.25% | **24.98%** |
| Ban Top-3 | 28.41% | **31.51%** |
| Log loss | 4.345 | 4.356 |

提升主要来自 Pick 阶段，尤其是首轮 Pick：序列顺序确实提供了集合特征没有的信息。

---

## 3. 最终指标

### 3.1 2026 H2 留出（干净口径）

| 指标 | PPO + MLP BC（v3） | **PPO + 序列 BC（v4）** |
|---|---:|---:|
| Top-1 | 12.86% | **13.39%** |
| Top-3 | 23.01% | **26.49%** |
| Log loss（T=1.45 校准） | 4.516 | **4.218** |
| MRR | 0.2264 | **0.2509** |

### 3.2 完整 2026（描述性，含 H1 调参期）

| 指标 | PPO + MLP BC | **PPO + 序列 BC** |
|---|---:|---:|
| Top-1 | 14.66% | **15.56%** |
| Top-3 | 26.50% | **30.80%** |
| Log loss（T=1.45 校准） | 4.103 | **3.774** |
| MRR | 0.2551 | **0.2860** |

> 完整 2026 包含 H1 调参期，只能作为描述；对外引用 H2 的 26.49%。

### 3.3 大盘先验

序列模型 + 当前大盘（match, 0.4）反而略差：

| 指标 | 无大盘 | 当前大盘 |
|---|---:|---:|
| H2 Top-3 | **26.24%** | 25.03% |
| 完整 Top-3 | **30.04%** | 29.06% |

因此部署版序列 agent **不使用 dapan**；大盘模式保留给 MLP/实验。

---

## 4. 页面

页面现在默认加载序列模型（如果 checkpoint 存在），单局 / BO7 都使用它：

```bash
python scripts/draft_server.py --port 8787
# http://127.0.0.1:8787
```

- 单局：序列前缀从当前 `DraftState` 的已选英雄顺序重建；
- BO7：跨局使用 `SeriesState` 的全局 BP 已用池；第 7 局盲选同样支持；
- 页面显示 Top-3 推荐，agent 用确定性 argmax 落子。

---

## 5. 复现

```bash
# 训练序列 BC
python scripts/train_bc_seq.py \
  --epochs 15 --d-model 64 --layers 2 --heads 4 --batch-size 64 \
  --out runs/bc_seq --report reports/bc_seq_metrics.json

# H1 调参 / H2 留出 + 完整描述
python scripts/evaluate_seq_blend.py \
  --ppo runs/ppo/v3_phase_ft2/policy_final.pt \
  --bc runs/bc_kpl_v3/policy_bc.pt \
  --seq runs/bc_seq/policy_seq.pt \
  --out reports/seq_blend_tuning.json
```

产物：

| 文件 | 内容 |
|---|---|
| `runs/agent_kpl_v4_seq/agent.json` | 最终配置与指标 |
| `runs/agent_kpl_v4_seq/policy_ppo.pt` | PPO |
| `runs/agent_kpl_v4_seq/policy_seq.pt` | 序列 BC |
| `reports/bc_seq_metrics.json` | 序列 BC 单独评估 |
| `reports/seq_blend_tuning.json` | H1/H2 + 完整融合评估 |

---

## 6. 边界

- H2 只有 11,980 个决策，Top-3 的 95% CI 约 ±0.8 个百分点；提升是点估计。
- 完整 2026 含调参期，不能当纯留出。
- 序列模型目前只接入 **页面/专家推荐**；`evaluate.py` 的模拟器对战仍用无状态策略，`freeze_agent.py` / `score_shadow.py` 也还是 MLP BC 融合。把它们切到序列运行时，需要把序列前缀写进 sealed/回放（下一步）。
- BO7 胜负仍是模拟结果（蓝方 55% 基准），不是真实预测。
