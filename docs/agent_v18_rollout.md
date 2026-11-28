# v18：rollout rerank（负结果）

> 目标：对 BC Top-K 候选，用 BC 自博弈补全剩余 BP，再用逐场 as-of
> 选手条件化 5v5 value 模型给完整阵容打分，选期望胜率最高的候选。
> 结果：**rollout rerank 低于纯 BC**；价值模型本身在完整阵容上有效，
> 但候选级增量不足以覆盖 BC 先验。

---

## 1. 实现

1. 用 v12（PPO + 双序列模型，`SeqBlendRuntime`）给出每个 Pick 的 Top-K 候选；
2. 对每个候选：
   - 复制当前 `DraftState`，应用候选；
   - 用同一 v12 自博弈补全剩余 Ban/Pick；
   - 用 `player_value_asof_scorer.npz`（逐场 as-of 玩家池 + 近 20 局状态，
     完整 5v5 AUC 0.6305）给最终 10 个 Pick 打分；
3. 蓝方选 `P(team1 win)` 最大，红方选最小；
4. 只评估二轮 Pick（pick2，step 16–19），2026-10 的 **100 局 / 400 个决策**，
   K=5；另在 40 局子集上做 3 次 stochastic rollout 对照。

价值模型验证：在 1,476 场 2026-01→10 的完整阵容上 AUC **0.6333**，说明
scorer 接口本身没有坏。

## 2. 结果（2026-10，100 局 / 400 个 pick2 决策，K=5）

| 方案 | Top-1 | Top-3 |
|---|---:|---:|
| BC（v12） | **16.50%** | **37.00%** |
| rollout deterministic | 9.75% | 27.75% |

配对 bootstrap（2,000 次，200 个可导出决策样本）：Top-1 **-7.5pp**（95% CI `[-13.5, -1.5]`），Top-3 **-6.5pp**（95% CI `[-13.0, 0.0]`）。

40 局子集（160 决策）对照：

| 方案 | Top-1 | Top-3 |
|---|---:|---:|
| BC | **14.38%** | **36.88%** |
| rollout deterministic | 10.63% | 30.00% |
| rollout stochastic ×3 | 8.75% | 30.63% |
| BC rank + 0.25·value | 14.38% | 36.88% |
| BC rank + 0.50·value | 12.50% | 36.88% |

候选覆盖：专家动作只有 **50.25%** 落在 BC Top-5 内；即使只看覆盖到的样本，
rollout 的 Top-3 value rank 也只有 27.75%，低于 BC 的 37.00%。


## 2.1 draft-only value 对照

完整 value 的 AUC 0.63 主要来自 Elo/选手强度。用 `--variant draft` 去掉 Elo 和
近 20 局 form，只保留 hero one-hot + 选手英雄池/top1/top3/位置匹配：

| 模型 | 完整阵容 AUC |
|---|---:|
| full（Elo + form + player） | 0.6333 |
| draft-only（hero + player-pool fit） | 0.5234 |

draft-only scorer 的 rollout（100 局 / 400 个 pick2 决策，K=5）：

| 方案 | Top-1 | Top-3 |
|---|---:|---:|
| BC | **16.50%** | **37.00%** |
| rollout + draft-only value | 10.50% | 28.75% |

仍然低于 BC。说明即使去掉了队伍/选手常数，当前 **hero + 选手池** 的候选增量
也不足以支撑 self-play rollout；不是“Elo 掩盖了 draft 信号”这么简单。

## 3. 解释

- 完整 5v5 value 的 AUC 0.63 主要来自 **战队 Elo / 选手强度 / 版本**，这些
  对同一状态的所有候选是常数；候选之间的 hero/选手池差异信号很弱；
- BC 自博弈补全不是真实对手模型，rollout 引入的方差大于候选价值差；
- 反事实选手-英雄分配是启发式（按位置匹配），候选阵容的 player-pool
  特征与真实最终阵容分布有偏移；
- 纯 value 或小权重 blend 都没有超过 BC，说明当前 value 不能做 pick2 rerank。

## 4. 结论

- **不部署 rollout rerank**；
- 保留 `scripts/evaluate_rollout_rerank.py` 和 `player_value_asof_scorer.npz`
  作为后续 simulator / MCTS 的评估骨架；
- 下一步若继续，必须做 **draft-only value**（控制队伍/选手固定效应）或
  真正的 simulator，而不是用完整胜负模型直接给候选阵容排序。

## 5. 复现

```bash
# 1) 训练并保存完整 5v5 scorer
python scripts/train_player_value_asof.py \
  --model-out data/processed/player_value_asof_scorer.npz

# 2) rollout rerank（pick2，40 局，K=5）
python scripts/evaluate_rollout_rerank.py \
  --max-games 40 --top-k 5 --phase pick2 \
  --out reports/rollout_rerank.json

# 3) 随机补全 ×3
python scripts/evaluate_rollout_rerank.py \
  --max-games 40 --top-k 5 --phase pick2 --rollouts 3 \
  --out reports/rollout_rerank_r3.json
```
