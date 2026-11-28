# KPL BP Agent v5：滚动窗口 + 序列模型

> v5 的关键不是新架构，而是**用上了 2026 H1 的数据**。  
> 训练截止 2026-06-30，2026 H2 完全留出：PPO + 序列 BC **Top-1 20.53% / Top-3 36.36%**。

---

## 1. 为什么提升这么大

v4 的序列模型只训练到 2025 年底，2026 H1 完全没用；但 2026 H1 与 H2 是同一赛季、同一批队伍、相近的英雄池。

v5 改成滚动窗口：

| 项 | 设置 |
|---|---|
| 训练 | 2024-10-02 – 2026-06-30 |
| 留出测试 | 2026-07-01 – 2026-10-27 |
| 训练对局 | 2,887 局（其中可完整回放 2,791） |
| 训练决策 | 49,640 |
| 测试决策 | 11,980 |
| 英雄先验表 | 同样只用 2026-07-01 之前的对局 |

这不是“看了答案”：H2 的比赛、系列赛、日期都在训练截止之后；英雄表也没有用 H2 数据。

---

## 2. 模型

- 序列 Transformer：d_model=48，4 heads，2 layers，10 epochs；
- 序列输入：本局之前的 `(hero, ban/pick, side, step)`；
- 与 PPO 分阶段融合：

| 阶段 | 序列 BC | PPO |
|---|---:|---:|
| 首轮 Ban | 1.0 | 0.0 |
| 首轮 Pick | 0.8 | 0.2 |
| 二轮 Ban | 1.0 | 0.0 |
| 二轮 Pick | 0.5 | 0.5 |

温度 T=0.85（H1 校准，不改变排序）。

---

## 3. 2026 H2 留出结果

| 指标 | PPO + MLP BC | **PPO + 滚动序列** |
|---|---:|---:|
| Top-1 | 13.36% | **20.53%** |
| Top-3 | 24.84% | **36.36%** |
| Log loss（校准） | 4.375 | **3.455** |
| MRR | 0.2397 | **0.3335** |

纯序列 BC（不融合 PPO）：

| 指标 | 值 |
|---|---:|
| Top-1 | 19.22% |
| Top-3 | 33.39% |
| Log loss | 3.536 |
| Pick Top-3 | 31.12% |
| Pick1 Top-3 | 38.54% |
| Ban Top-3 | 35.66% |

> 这些是 H2 留出，不是完整 2026；完整 2026 会包含训练月份，不能报。

---

## 4. 为什么不是数据泄漏

- 训练按**日期**截断，H2 的所有对局都在截止之后；
- 英雄先验表同样按日期截断；
- 测试集没有参与训练、早停或权重搜索；
- 四阶段融合权重和温度只在 H1 上调，H2 只做最终测试。

仍有一个建模假设：H1 与 H2 队伍/版本相近。如果版本发生大改，滚动模型需要重新训练。

---

## 5. 页面

页面现在默认加载 v5：

```bash
python scripts/draft_server.py --port 8787
# http://127.0.0.1:8787
```

- 单局 / BO7 都使用滚动序列运行时；
- 英雄先验表从 `runs/agent_kpl_v5_seq/hero_meta.npz` 覆盖；
- 序列前缀从当前 `DraftState`/`SeriesState` 重建；
- 概率按 T=0.85 校准。

---

## 6. 复现

```bash
# 滚动训练（截止 2026-07-01）
python scripts/train_bc_seq.py \
  --test-start 2026-07-01 \
  --epochs 10 --d-model 48 --layers 2 --heads 4 --batch-size 32 \
  --out runs/bc_seq_roll --report reports/bc_seq_roll_metrics.json

# H1 调参 / H2 留出（表也用同一截止日）
python scripts/evaluate_seq_blend.py \
  --seq runs/bc_seq_roll/policy_seq.pt \
  --table-cutoff 2026-07-01 \
  --out reports/seq_blend_roll_aligned.json
```

产物：

| 文件 | 内容 |
|---|---|
| `runs/agent_kpl_v5_seq/agent.json` | 最终配置和指标 |
| `runs/agent_kpl_v5_seq/policy_ppo.pt` | PPO |
| `runs/agent_kpl_v5_seq/policy_seq.pt` | 滚动序列 BC |
| `runs/agent_kpl_v5_seq/hero_meta.npz` | 截止 2026-07 的英雄先验 |
| `reports/bc_seq_roll_metrics.json` | 滚动序列 BC 评估 |
| `reports/seq_blend_roll_aligned.json` | 对齐表的 H1/H2 融合评估 |

---

## 7. 边界

- H2 11,980 个决策，Top-3 的 95% CI 约 ±0.9 个百分点；提升很大，但不是无限样本。
- 胜率仍然没有证明；这是专家一致性，不是真实比赛胜率。
- 页面 BO7 的胜负是模拟结果，不是预测。
- `freeze_agent.py` / `score_shadow.py` 仍使用 MLP BC 融合；序列前缀还没写进 sealed/回放，下一步再接。
- 若版本/队伍大改，滚动窗口需要重新训练并重新留出验证。
