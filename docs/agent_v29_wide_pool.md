# Agent v29：候选池、排序器与分路构成

> 这一版修正了 v25 的一个结论性错误：**"扩候选池会掉点"只对逐候选 MLP 成立，
> 不是池子本身有害**。修正后，不引入任何新数据，2026-10 留出 Top-3 从 47.85% 提到 50.15%。

## 1. 问题

v25 做了受控消融：把候选池从 6.3 个扩到 27.1 个，覆盖率 62.8% → 90.7%，
Ban Top-3 反而 50.6% → 48.8%，于是关闭了"候选生成"这条线。

但那次的变量是**池子**，排序器始终是同一个 32 单元逐候选 MLP。
逐候选打分的模型看不到"另一个候选"，而 ban/pick 本质上是集合决策
（ban 掉 A 之后对手会转 B）。所以那次消融无法区分：

- 池子里的候选本来就不该进来（池子错），还是
- 排序器没有能力处理更大的池子（模型错）。

## 2. 三个实验，三步拆解

| 步骤 | 做法 | 结果 |
|---|---|---|
| 1. 扩池要不要钱 | 冻结 v25 权重，不重训，只把池子放到 top-15 union | **+0.55pp**（47.85 → 48.40） |
| 2. 换排序器 | 同一张候选表，逐候选 MLP / 候选间 attention / LightGBM LambdaRank，各 8 seed | MLP 显著掉 **−2.06pp**；attention **+1.15pp**；LambdaRank −0.97pp（ban） |
| 3. 补特征 | 加 6 维分路构成（我方/对方缺哪个分路、denial 价值） | MLP **+1.94pp**、attention **+0.97pp**（ban）；pick **+2.24pp**（MLP） |

所以 v25 的负结果是"排序器 × 特征"的组合问题：**池子本身是免费的 +0.55pp，
而 MLP 之所以在宽池上崩，一半是架构（看不到候选间竞争）、一半是特征（深层候选没有任何独立信号）**。

## 3. 最终配置

| 阶段 | 池子 | 排序器 | 特征 | seed |
|---|---|---|---|---|
| Ban | top-15 union | candidate self-attention（2 层，4 头，d=48） | v24 特征 43 维 + 构成 6 维 | 8 |
| Pick | top-15 union | 逐候选 MLP（32 单元，masked listwise loss） | 同上 | 8 |

为什么两个阶段要不同的模型：

- **Ban 是互动决策**：ban 掉 A，对手的下一手会变，候选之间需要互相"看见"；
- **Pick 是补位 + 绝活决策**：分路构成和选手英雄池已经解释了大部分方差，
  点式模型在 2,300 条样本上更不容易过拟合（attention 在 pick 上 −0.85pp）。

## 4. 顺带修掉的 bug

v25 的 listwise 训练没有屏蔽 padding：候选数少于批内最大长度时，补零槽位
会分走 softmax 的概率质量，池子越小稀释越重。v29 的 MLP 用
`masked_fill(pad, -1e9)` 修掉，pick 上单独带来 **+0.91pp**（CI `[+0.06,+1.82]`）。

## 5. 负结果（都已做过对照，不要再试）

- **更细的阶段头**（ban1/ban2/pick1/pick2 各自一个模型）：−1.30pp。
  训练集 2,300 决策摊到 4 个头只剩 500–600，ban1 掉 5.15pp 最明显；共享结构本身是正则。
- **hard-negative 过滤**（丢掉两个 base 模型都排到 8 名以后的候选）：
  ban 明显变差。原因是训练时看不到的深层候选在测试时仍在池子里，分布不匹配。
- **集成/校准**：score mean、prob mean（T=0.5–3）、投票、中位数、按 val 加权，
  全部在 ±0.15pp 内。8 seed 的 score mean 已经饱和，Top-k 对单调变换不敏感。
- **LightGBM LambdaRank**：ban 上稳定差 1–2pp，pick 上比 MLP 略好但不如"MLP + 构成特征"。

## 6. 复现

```bash
python scripts/evaluate_selector_v27.py --models mlp attn lgbm --pools base wide full   # 池 × 排序器
python scripts/evaluate_selector_v28.py --pool wide --models mlp attn                   # 构成特征
python scripts/evaluate_selector_v30_phase_heads.py                                     # 细阶段头（负结果）
python scripts/analyze_selector_v29_aggregation.py                                      # 集成/校准（饱和）
python scripts/freeze_selector_v29.py --ban-arch attn --pick-arch mlp --pool wide --composition 1
python scripts/verify_selector_runtime.py --selector-ban runs/selector_v29_ens_ban.pt \
                                          --selector-pick runs/selector_v29_ens_pick.pt
```

候选表缓存在 `runs/selector_v27_rows.pt`，重跑模型部分秒级；base logits 缓存在
`runs/selector_v25_cache.pt`（4 分钟可重建）。

## 7. 边界

- 2026-10 留出：Ban 52.85 / Pick 47.45（+2.30pp）。
  11 月 forward（620 决策）：Ban **38.86（+2.46pp）**、Pick 37.15（−1.05pp）、合计 38.00（**+0.70pp**）。
  **ban 头的增益跨分布成立，pick 头不稳健**（288 个 pick 决策，标准误约 4pp）。
- 训练窗口仍是 Aug（2,300 决策）。v21 已证明扩到 8,000 不涨，所以没有加大；
- 构成特征只有 6 维，交互项受样本量限制没有加；
- 11 月 pick 回退的最可能原因是 role 对齐质量（`battle_player_list` 无 position 字段），
  与构成特征直接相关——这是下一个该修的工程点；
- Top-1 停在 29.5/23.5：教练私有信息（训练赛、选手状态、对手准备）不在公开 BP 记录里。
