# v20：listwise selector（正结果，实验）

> 不新增 value，而是对 **v9/v12 的 union 候选** 做上下文 listwise 选择。
> 2026-09 训练，2026-10 完全留出：
> **Top-1 25.27% → 26.15%（+0.88pp，CI 不跨 0）**，
> **Top-3 44.85% → 46.00%（+1.15pp，CI [0.27, 2.06]）**。
> 两个 seed 稳定；但训练集只有 780 个 Sep 决策，先作为实验候选，不直接改默认。

---

## 1. 方法

候选生成：

1. v12（PPO + 双序列 + 关系/91m meta prior）；
2. v9（双序列 rolling，无 prior）；
3. 每个状态取两边 Top-5 的并集（union coverage Top-5 **61.5%**）。

每个候选的特征（不使用队伍/教练 ID）：

- v12 / v9 的 z-score；
- v12 / v9 的 reciprocal rank；
- 英雄 role one-hot；
- 英雄全局 pick/ban 率；
- 阶段 one-hot、蓝/红、Ban/Pick；
- 可选：91m meta、关系 pick/ban2 先验（no-prior 消融会去掉）。

模型：2 层 MLP（22→32→1），listwise cross-entropy，训练 180 epoch，L2/dropout。
训练只使用 2026-09，测试 2026-10；v9/v12 的 cutoff 都是 2026-09-30。

## 2. 结果（2026-10，3,300 决策）

| 方案 | Top-1 | Top-3 |
|---|---:|---:|
| v12 + 关系 + 91m meta | 25.27% | 44.85% |
| union oracle coverage | 49.36% | 61.52% |
| **selector（full）** | **26.15%** | **46.00%** |
| selector（no-prior 消融） | 26.06% | 46.09% |

配对 bootstrap：

```text
Top-1 +0.88pp, 95% CI [+0.33, +1.45]
Top-3 +1.15pp, 95% CI [+0.27, +2.06]
```

seed 43：

```text
Top-1 26.21%, Top-3 46.03%
Top-1 +0.94pp, CI [+0.24, +1.61]
Top-3 +1.18pp, CI [+0.24, +2.15]
```

两个 seed 的 Top-3 都在 46.0% 左右，增益方向一致。

## 3. 防泄漏 / 防模仿对照

| 对照 | Top-1 | Top-3 |
|---|---:|---:|
| 正常 selector | **26.15%** | **46.00%** |
| 测试时打乱候选特征 | 10.36% | 29.97% |
| 训练标签随机打乱 | 8.00% | 25.27% |
| no-prior 消融 | 26.06% | 46.09% |

- 打乱候选特征/标签后大幅下降，说明不是标签泄漏或单纯候选覆盖率；
- no-prior 消融几乎不降，说明增益主要来自 **v9/v12 的相对排序 + 英雄/阶段上下文**，
  不是关系快照或 91m meta 的未来信息；
- 特征里没有队伍 ID、教练 ID、选手 ID，也没有教练历史 Ban/Pick；
- 但 selector 的训练标签仍是 KPL 教练动作，属于 **行为选择器**，不是价值模型；
  它只能在 union 候选内选择，不能凭空生成教练动作，因此“模仿”边界比直接 BC 小，
  但仍需 forward 验证，不能宣称已经替代教练。

## 4. 结论

- **这是目前唯一在 10 月 OOS 上稳定超过 v12+prior 的 rerank/selector**；
- 训练集只有 780 个 Sep 决策，selector 仍可能过拟合；
- 先作为可选实验配置，默认页面不变；
- 下一步：接进 `score_today_match` / 页面，跑 11-08 及之后 forward；至少 300+
  决策后再决定是否设为默认。

## 5. 产物

```text
runs/candidate_selector_s42.pt          # full selector
runs/candidate_selector_noprior_s42.pt  # 无 prior 版本（推荐先试）
runs/candidate_selector_s43.pt          # seed 43
reports/candidate_fusion_selector_ppo.json
reports/candidate_fusion_selector_ppo_s43.json
```

复现：

```bash
python scripts/evaluate_candidate_fusion.py \
  --seed 42 \
  --out reports/candidate_fusion_selector_ppo.json \
  --selector-out runs/candidate_selector_s42.pt \
  --selector-noprior-out runs/candidate_selector_noprior_s42.pt
```
