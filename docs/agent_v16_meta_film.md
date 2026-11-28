# v16：91m meta FiLM（负结果）

> 目标：不再只在推理时给 logits 加 `alpha * prior`，而是把逐日 meta 作为
> FiLM 条件注入 v12 的全局上下文，让模型自己学习“版本/日期 → 英雄价值”。
> 结果：**Top-3 没有提升**，只把 log loss 降低约 0.02；logit prior 仍然是更好的用法。

---

## 1. 实现

- `SeqDraftPolicy` 新增 `n_meta_features` 和零初始化 `meta_film`：
  `g = g * (1 + tanh(gamma)) + beta`；
- 输入是 `data/processed/91m/meta_prior.npz` 的 124 维 as-of 向量
  （`prior[D]` 只使用 `date < D` 的 30 日赛事 win/pick/ban z-score）；
- 从 `bc_seq_v12a42` 初始化，保持 v12 结构（`--affinity-bias` 让 score head
  形状兼容），只训练 1–2 epoch。

## 2. 2026-10 留出（3,300 决策）

| 模型 | Top-1 | Top-3 | Log loss |
|---|---:|---:|---:|
| v12 base | 24.06% | **42.91%** | 3.1682 |
| v12 同条件 fine-tune（control） | **24.18%** | 42.21% | 3.1859 |
| v12 + meta FiLM | 23.79% | 42.15% | **3.1461** |

- meta FiLM 相对 control：Top-3 **-0.06pp**，log loss **-0.040**；
- 相对 v12 base：Top-3 **-0.76pp**，log loss **-0.022**；
- 分阶段：pick1 Top-3 42.93%（base 42.02%），但 ban2/pick2 下降；
- 训练集/验证集与 v12 相同，唯一差异是 meta FiLM 和 fine-tune。

## 3. 解释

- meta 信号本身有效：作为 **推理时 logit prior**，10 月 Top-3 +1.27pp；
- 但把它塞进一个小 Transformer 的全局 FiLM，模型没有足够数据/epoch 学会
  按日期重新定价 124 个英雄，反而在 ban2/pick2 过拟合；
- 这不是“meta 没用”，而是 **当前注入方式不如直接加先验**；
- 如果继续做，应该用更大的 meta encoder / 分阶段 FiLM / 从零训练，
  而不是在 v12 上 1 epoch fine-tune。

## 4. 结论

- **不部署 meta FiLM**；
- 当前最强配置仍是：`v12 + 关系先验 + 91m meta logit prior`
  （10 月 43.18% → 44.85%，+1.67pp，CI [0.91, 2.42]）；
- 代码保留 `--meta-prior` 和 `n_meta_features`，供后续从零训练或更大模型使用。

## 5. 复现

```bash
# control（同条件 fine-tune，不加 meta）
python scripts/train_bc_seq.py \
  --test-start 2026-10-01 --epochs 2 --lr 2e-4 --d-model 48 --seed 42 \
  --no-player-form --time-context --affinity-bias \
  --patch-descriptors runs/agent_kpl_v12_patch/patch_descriptors.npz \
  --raw-games <raw.jsonl> \
  --init runs/bc_seq_v12a42/policy_seq.pt \
  --out runs/bc_seq_v13ctrl2_s42 \
  --report reports/bc_seq_v13ctrl2_s42.json

# meta FiLM
python scripts/train_bc_seq.py \
  --test-start 2026-10-01 --epochs 2 --lr 2e-4 --d-model 48 --seed 42 \
  --no-player-form --time-context --affinity-bias \
  --patch-descriptors runs/agent_kpl_v12_patch/patch_descriptors.npz \
  --meta-prior data/processed/91m/meta_prior.npz \
  --raw-games <raw.jsonl> \
  --init runs/bc_seq_v12a42/policy_seq.pt \
  --out runs/bc_seq_v13meta2_s42 \
  --report reports/bc_seq_v13meta2_s42.json
```
