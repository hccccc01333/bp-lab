# KPL BP Agent v7：双序列模型集成

> 后续版本：v8 把训练窗口滚到 2026-10-27，10 月留出 Top-1 23.94% / Top-3 41.30%，见 [agent_v8_full.md](agent_v8_full.md)。本页保留 v7 的长窗口 H2 结果。

> v7 = v6 ranking 序列模型 + 第二个 seed（43）的 ranking 模型，推理时 logits 平均，再与 PPO 分阶段融合。  
> 2026 H2 留出：**Top-1 21.44% / Top-3 38.75%**。

---

## 1. 方法

- 两个序列模型使用同一滚动切分（训练 < 2026-07-01）和同一 rank loss（λ=0.2）；
- seed 42（v6）与 seed 43 的差异来自训练顺序/优化轨迹；
- 推理时：

```text
seq_logits = 0.5 * seq_42 + 0.5 * seq_43
logits     = (1 - w_phase) * PPO + w_phase * seq_logits
```

- 阶段权重：Ban1=0.9、Pick1=0.9、Ban2=1.0、Pick2=0.6；T=0.85。

---

## 2. 2026 H2 留出

| 指标 | v6 单模型 | **v7 双模型** |
|---|---:|---:|
| Top-1 | 20.82% | **21.44%** |
| Top-3 | 38.01% | **38.75%** |
| Log loss（校准） | 3.389 | **3.362** |
| 纯序列 Top-1 | 19.80% | **20.85%** |
| 纯序列 Top-3 | 36.13% | **37.17%** |

对照：PPO + MLP BC 的 H2 Top-3 是 24.84%。

---

## 3. 页面

```bash
python scripts/draft_server.py --port 8787
```

默认加载：

- `runs/agent_kpl_v7_ensemble/policy_seq.pt`（seed 42）
- `runs/agent_kpl_v7_ensemble/policy_seq_s43.pt`（seed 43）
- `runs/agent_kpl_v7_ensemble/hero_meta.npz`

单局 / BO7 都使用双模型平均。

---

## 4. 试过但不采纳

- **序列 PPO**：KL 强则几乎不动，KL 弱则专家 Top-3 退化；当前奖励/裁判不足。
- **MCTS rerank**：draft value 提高，但专家 Top-3 从 78.8% 掉到 63.5%（候选覆盖集）。
- **队伍静态先验**：H2 Top-3 仅 +0.03 个点，噪声级。
- **系列赛级 40 手上下文**：从零训练 H2 Top-3 31.40%，低于单局序列 33.39%；120 手全序列在 CPU 上过慢。
- **team embedding**：H2 PPO+team 37.05%，低于 v7 38.75%。
- **player hero-pool prior**：H2 38.74%，Pick Top-3 反而下降，不采纳。

---

## 5. 边界

- H2 11,980 个决策，Top-3 CI 约 ±0.9 个点。
- 这是专家一致性，不是真实比赛胜率。
- 双模型集成只提升约 0.7 个点；收益有限但稳定。
- `freeze_agent.py` / `score_shadow.py` 仍用 MLP BC 融合；序列运行时还没写进 sealed/回放。
