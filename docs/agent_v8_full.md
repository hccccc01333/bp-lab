# KPL BP Agent v8：滚动到 10 月 + 全量部署

> 后续版本：v9 在 v8 上加入 hard-negative ranking，10 月 Top-3 42.12%，见 [agent_v9_hardneg.md](agent_v9_hardneg.md)。

> v8 没有改模型结构，改的是**训练窗口**：把 2026 年 7–9 月的比赛加入训练，用 10 月做最近窗口留出。  
> 10 月留出（165 局 / 3,300 决策）：**Top-1 23.94% / Top-3 41.30%**，比 v7 的 20.85% / 36.91% 高 **4.39pp**（配对 95% CI [3.33, 5.48]）。

---

## 1. 为什么做 v8

v7 的训练截止是 2026-06-30，到 10 月已经落后 4 个月。KPL 的英雄优先级和队伍偏好变化很快，继续用 6 月前的模型会让“最近 meta”权重不足。

v8 分两步：

1. **滚动验证模型**：训练只到 2026-09-30，10 月完全留出；用来证明“加入 7–9 月数据”确实有效。
2. **全量部署模型**：在滚动模型基础上，把 10 月也并入训练，截止 2026-10-27；用于页面和后续 forward test。

---

## 2. 滚动验证

### 2.1 切分

| 项 | 设置 |
|---|---|
| 训练 | 2024-10-01 – 2026-09-30（702 个可回放系列赛，57,980 决策） |
| 留出 | 2026-10-01 – 2026-10-27（41 个系列赛 / 165 局，3,300 决策） |
| 英雄表 | 只用 2026-09-30 之前的比赛 |
| 初始化 | v7 的两个 sequence checkpoint（seed 42 / 43） |
| 微调 | 6 epochs，lr=3e-4，rank λ=0.2，batch=16 |

留出月份没有参与训练、早停、英雄表或权重搜索。

### 2.2 结果

| 指标 | v7 | **v8 seed42** | **v8 seed43** | **v8 双模型** |
|---|---:|---:|---:|---:|
| 纯序列 Top-1 | 19.76% | 23.18% | 22.12% | **22.85%** |
| 纯序列 Top-3 | 34.58% | 40.55% | 40.00% | **40.73%** |
| 页面融合 Top-1 | 20.85% | 23.55% | — | **23.94%** |
| 页面融合 Top-3 | 36.91% | 41.24% | — | **41.30%** |

双模型融合使用与 v7 相同的阶段权重（Ban1=0.9、Pick1=0.9、Ban2=1.0、Pick2=0.6）和 T=0.85。

分阶段（v8 双模型融合）：

| 阶段 | Top-1 | Top-3 |
|---|---:|---:|
| 首轮 Ban | 46.97% | 64.39% |
| 首轮 Pick | 25.05% | 41.92% |
| 二轮 Ban | 12.12% | 29.90% |
| 二轮 Pick | 16.97% | 34.39% |
| Pick 总体 | 21.82% | 38.91% |
| Ban 总体 | 26.06% | 43.70% |

配对 bootstrap（同一批 3,300 个决策，v8 − v7 的融合 Top-3）：**+4.39pp，95% CI [3.33, 5.48]**。

---

## 3. 全量部署模型

滚动验证通过后，用 v8-oct 的两个 checkpoint 继续在 **全部数据（截止 2026-10-27）** 上微调 1 个 epoch（lr=2e-4），产出：

```text
runs/agent_kpl_v8_final/
  policy_seq.pt       # seed 42
  policy_seq_s43.pt   # seed 43
  hero_meta.npz       # 全量 5-ban 数据
  policy_ppo.pt       # 与 v7 相同的 PPO
  agent.json
```

**注意**：全量模型把 10 月纳入了训练，因此它**没有** 10 月之后的干净留出。上面 41.30% 的数字来自滚动模型，不是全量模型；不要拿全量模型在 10 月上的 in-sample 指标当结论。

---

## 4. 页面与冻结

页面和冻结器默认已切到 v8：

```bash
python scripts/draft_server.py --port 8787
# http://127.0.0.1:8787
```

- 单局 / BO7 都使用双序列模型；
- 首 Ban Top-3 会随 v8 更新；
- `scripts/freeze_agent.py` 默认打包 v8 的 model/seq/seq2/hero-table 哈希。

---

## 5. 复现

```bash
# 1) 滚动模型（截止 9/30）
python scripts/train_bc_seq.py --test-start 2026-10-01 \
  --epochs 6 --patience 2 --lr 3e-4 --batch-size 16 \
  --d-model 48 --heads 4 --layers 2 --rank-coef 0.2 --seed 42 \
  --init runs/agent_kpl_v7_ensemble/policy_seq.pt \
  --out runs/bc_seq_oct42 --report reports/bc_seq_oct42_metrics.json

python scripts/train_bc_seq.py --test-start 2026-10-01 \
  --epochs 6 --patience 2 --lr 3e-4 --batch-size 16 \
  --d-model 48 --heads 4 --layers 2 --rank-coef 0.2 --seed 43 \
  --init runs/agent_kpl_v7_ensemble/policy_seq_s43.pt \
  --out runs/bc_seq_oct43 --report reports/bc_seq_oct43_metrics.json

# 2) 10 月留出对比
python scripts/evaluate_oct_holdout.py \
  --new-dir runs/bc_seq_oct42 \
  --new-seq2 runs/bc_seq_oct43/policy_seq.pt \
  --out reports/oct_holdout_v8_ensemble.json

# 3) 全量部署模型（无 test，仅训练/保存）
python scripts/train_bc_seq.py --test-start 2026-10-28 --no-test --table-all \
  --epochs 2 --patience 1 --lr 2e-4 --batch-size 16 \
  --d-model 48 --heads 4 --layers 2 --rank-coef 0.2 --seed 42 \
  --init runs/bc_seq_oct42/policy_seq.pt \
  --out runs/agent_kpl_v8_final_s42
```

---

## 6. 边界

- 10 月只有 3,300 个决策，Top-3 的 95% CI 约 ±1.7pp；配对比较的方差更小，但仍是单月样本。
- 这是**专家动作一致性**，不是真实比赛胜率；没有证据表明 v8 能提高比赛胜率。
- 10 月留出只覆盖一个版本/一个月，不能外推到版本大改后的赛季。
- 全量模型不能再用 10 月做干净评估；下一次 forward test 应该用 11 月及之后的比赛。
