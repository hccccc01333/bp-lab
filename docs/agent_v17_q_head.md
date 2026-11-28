# v17：Q(s,a) / action-value head（负结果）

> 目标：不再只做 V(s)，而是在 v12 的 action-token Transformer 上并联一个
> `Q(s,a)` head，用真实 BP 的胜负训练，再用它对 BC 候选做 rerank。
> 结果：**Q 排序远差于随机/BC**，blend 后 Top-3 明显下降；事实数据里的
> Q(s,a) 不可识别，必须用反事实/rollout 或 simulator。

---

## 1. 实现

- `SeqDraftPolicy` 新增 `q_head`：输入与 policy score head 相同的候选表征
  `[hero_emb, hero_features, ctx, g, ...]`，输出标量 Q；
- 训练目标：**行动方胜率**（blue action 用 `blue_win`，red action 用 `1-blue_win`），
  BCE，`q_coef=0.5`，与 BC loss 联合训练；
- 从 `bc_seq_v12a42` 初始化，保持 v12 结构（`--affinity-bias`），2 epoch、lr 2e-4；
- 评估时 Q 对全部合法英雄排序；blend 用每行 z-score 后的
  `policy + beta * Q`。

## 2. 2026-10 留出（3,300 决策）

| 模型 | Top-1 | Top-3 | Log loss |
|---|---:|---:|---:|
| v12 base | 24.06% | **42.91%** | 3.1682 |
| 同条件 control fine-tune | 24.18% | 42.21% | 3.1859 |
| v12 + Q head（policy） | 23.97% | 42.52% | 3.1823 |
| Q 单独排序 | 2.12% | 5.61% | — |
| policy + 0.25·Q | 20.58% | 39.21% | — |
| policy + 0.50·Q | 13.82% | 30.82% | — |

- Q 单独 Top-1 **2.12%**，Top-3 **5.61%**，远低于 BC 的 24%/43%，也低于随机
  合法英雄的期望；
- 即使只加 0.25 权重，Top-3 也从 42.5% 降到 39.2%；
- Q head 没有提供可用的候选增量。

## 3. 原因

- 训练数据只有**事实动作**：每个状态只有一个候选有标签，其余 100+ 个候选
  没有反事实胜负；
- BCE 在严重类别不平衡下可以把 Q 压到接近常数，模型学到的更多是
  “这个状态哪边会赢”，而不是“换一个英雄会怎样”；
- 这不是调参问题，是**因果识别问题**：没有 simulator / rollout / 反事实
  估计，事实 Q(s,a) 不能可靠排序。

## 4. 结论

- **不部署 Q head**；`--q-coef` 默认 0；
- 代码保留 `q_head` 和 `return_q` 接口，后续可用于 simulator/rollout 的
  action-value 蒸馏；
- 下一步应做 **candidate → 用 BC/对手模型补全 → 全 5v5 value model 打分**
  的 rollout rerank，或训练一个真正的 simulator，而不是继续在事实动作上
  硬拟合 Q。

## 5. 复现

```bash
python scripts/train_bc_seq.py \
  --test-start 2026-10-01 --epochs 2 --lr 2e-4 --d-model 48 --seed 42 \
  --no-player-form --time-context --affinity-bias --q-coef 0.5 \
  --patch-descriptors runs/agent_kpl_v12_patch/patch_descriptors.npz \
  --raw-games <raw.jsonl> \
  --init runs/bc_seq_v12a42/policy_seq.pt \
  --out runs/bc_seq_v17q2_s42 \
  --report reports/bc_seq_v17q2_s42.json
```
