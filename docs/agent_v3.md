# KPL BP Agent v3：分阶段 PPO × BC 融合

> v3 在 v2 的基础上做了三件事：  
> 1) 修复 BC 的系列赛比分特征；  
> 2) 用全部 5-Ban 历史训练部署版 BC；  
> 3) 把固定融合权重改成**按 BP 阶段自适应**，并用 2026 上半年调参、下半年留出验证。

---

## 1. 最终策略

```text
logits = (1 - w_phase) * PPO_logits + w_phase * BC_logits
```

| 阶段 | BC 权重 | 理由 |
|---|---:|---|
| 首轮 Ban | **1.0** | PPO 的 Ban 几乎完全 off-meta；纯 BC 最稳 |
| 首轮 Pick | 0.7 | BC 为主，保留一点 PPO 的局势信号 |
| 二轮 Ban | **1.0** | 同上，BC 明显更好 |
| 二轮 Pick | 0.5 | PPO 的针对/补位信号开始有用 |

温度校准 `T = 1.2`，只影响概率显示，不改变 Top-k。

阶段权重在 **2026 H1**（16,620 个决策）上搜索，**2026 H2**（11,980 个决策）留出测试；模型本身冻结，不参与调参。

---

## 2. 数据与训练

| 项 | 数值 |
|---|---:|
| 5-Ban 对局 | 3,463 局 |
| 研究 BC 训练（< 2026） | 1,987 局 / 35,040 决策 |
| 部署 BC 训练（全历史） | 3,463 局 / 64,360 决策 |
| 2026 H2 留出 | 11,980 决策 |
| 动作空间 | 124 英雄 |

修复点：BC 回放现在传入 `series_score_blue_before / series_score_red_before`，此前所有局都是 0-0，G2–G7 的领先/落后信息完全丢失。

研究 BC（只用到 2025）：

| 指标 | v2 BC（无比分） | **v3 BC（有比分）** |
|---|---:|---:|
| 总体 Top-1 | 13.07% | **13.23%** |
| Pick Top-1 | 8.10% | **8.83%** |
| Pick2 Top-1 | 8.37% | **9.06%** |
| 总体 Top-3 | 22.62% | 22.65% |
| Log loss | 4.328 | 4.345 |

比分特征的收益集中在 Pick，幅度不大，但方向正确；部署版用全历史数据（64,360 决策），验证 Top-1 14.0%。

---

## 3. 结果

### 3.1 2026 H2 留出（干净口径）

| 指标 | 全局 0.5 | **v3 分阶段** |
|---|---:|---:|
| Top-1 | 12.28% | **12.61%** |
| Top-3 | 21.63% | **23.64%** |
| Log loss（校准后） | 4.129 | 4.264 |
| MRR | 0.2220 | **0.2299** |

分阶段权重带来 **+2.0 个点 Top-3**；代价是 log loss 略差（BC 更自信，温度校准后仍比全局高 0.13）。

### 3.2 完整 2026（描述性，含调参期）

| 指标 | v3 分阶段 | Meta 基线 |
|---|---:|---:|
| Top-1 | **14.40%** | 9.51% |
| Top-3 | **27.21%** | 16.99% |
| Log loss | **3.947** | 4.454 |
| MRR | **0.2576** | 0.1874 |

分阶段：

| 阶段 | Top-1 | Top-3 |
|---|---:|---:|
| 首轮 Ban | **34.48%** | **49.53%** |
| 首轮 Pick | 8.23% | 19.72% |
| 二轮 Ban | 8.11% | 19.18% |
| 二轮 Pick | 13.01% | **28.18%** |

> 完整 2026 的数字包含 H1 调参期，只能作为描述；对外应引用 H2 留出。

### 3.3 模拟器（64 个 BO7）

| 对手 / 裁判 | 胜率 | 95% CI | value margin | 覆盖 |
|---|---:|---|---:|---:|
| Meta / 训练裁判 | 50.0% | [38.1, 61.9] | +0.049 | 1.00 |
| Meta / 独立裁判 | 51.6% | [39.6, 63.4] | +0.048 | 1.00 |
| Value-greedy | 48.4% | [36.6, 60.4] | -0.006 | 1.00 |
| Random | 57.8% | [45.6, 69.1] | +0.371 | 1.00 |

与 v2 全局融合相比：

- 专家 Top-3：24.9% → **27.2%**（完整 2026）或 H2 21.6% → **23.6%**；
- vs Meta：0.531 → **0.500**（训练裁判），独立裁判 0.516；
- vs Value-greedy：0.516 → 0.484，value margin 基本打平（-0.006）。

这是一个明确的取舍：**用一点弱裁判胜率换专家一致性**。由于胜率 CI 本来就跨 0.5，而“选得像职业”是当前更可信的指标，v3 选择后者。

### 3.4 部署模式：当前大盘先验

把当前 Camp 赛事大盘（segment=`match`，weight=0.4）混入 meta 特征，**不重新训练**，直接在推理时使用：

| 指标 | 无大盘（研究口径） | 当前大盘（部署口径） |
|---|---:|---:|
| 完整 2026 Top-1 | 14.40% | **16.08%** |
| 完整 2026 Top-3 | 27.21% | **30.45%** |
| Pick Top-3 | 23.10% | **28.72%** |
| Pick1 Top-3 | 19.72% | **25.75%** |
| vs Meta（64 BO7） | 50.0% | **56.2%** |
| vs Value-greedy | 48.4% | 48.4% |
| 分路覆盖 | 1.00 | 1.00 |

**重要**：当前大盘快照包含 2026 测试期，所以上表是**描述性、带泄漏**的，不能当作干净留出。它只说明“把当前版本 meta 接进来”方向可行；真实效果必须用 forward testing 验证。

启动部署模式：

```bash
python scripts/draft_server.py --port 8787   --dapan data/processed/dapan_prior.parquet --dapan-segment match --dapan-weight 0.4
```

---

## 4. 复现

```bash
# 研究 BC（2026 留出）
python scripts/train_bc_kpl.py \
  --epochs 25 --val-frac 0.1 --batch-size 128 --threads 2 \
  --out runs/bc_kpl_v3 --report reports/bc_kpl_v3_metrics.json

# 部署 BC（全历史；不要再用 2026 报指标）
python scripts/train_bc_kpl.py --full-history \
  --epochs 20 --val-frac 0.05 --batch-size 128 --threads 2 \
  --out runs/bc_kpl_full --report reports/bc_kpl_full_metrics.json

# 分阶段权重搜索 + 温度校准
python scripts/tune_blend.py \
  --ppo runs/ppo/v3_phase_ft2/policy_final.pt \
  --bc runs/bc_kpl_v3/policy_bc.pt \
  --out reports/blend_phase_tuning.json

# 完整 2026 专家一致性
python scripts/evaluate_expert.py \
  --policy runs/ppo/v3_phase_ft2/policy_final.pt \
  --policy2 runs/bc_kpl_v3/policy_bc.pt \
  --phase-weights 1.0,0.7,1.0,0.5 --temperature 1.2 \
  --meta-mode full --out reports/expert_phase_blend_full.json

# BO7 + 独立裁判
python scripts/evaluate.py \
  --policy runs/ppo/v3_phase_ft2/policy_final.pt \
  --policy2 runs/bc_kpl_v3/policy_bc.pt \
  --phase-weights 1.0,0.7,1.0,0.5 --temperature 1.2 \
  --episodes 64 --bo 7 --independent data/models/outcome_ensemble.joblib \
  --out reports/eval_phase_blend_ind.json
```

### 交互页面

```bash
python scripts/draft_server.py --port 8787
# http://127.0.0.1:8787
```

页面默认已经使用 v3 分阶段权重和 `T=1.2`。右上角可切换 **单局 / BO7**：

- BO7 显示系列赛比分、当前局数、双方边位；
- 全局 BP 已用池跨局生效；
- 3-3 第 7 局进入巅峰对决盲选；
- 每局胜负由 `ConstantSimulator` 模拟（蓝方 55% 基准），仅用于推进系列赛，不是真实胜率预测。

### 4.5 前瞻验证

赛前冻结、赛后结算的工具已经可用：

```bash
python scripts/freeze_agent.py --match-id <id> --blue-team <team> --red-team <team>
python scripts/score_shadow.py --sealed runs/shadow/<id>/sealed.json --bp-json <bp.json>
```

冻结包包含 checkpoint / 英雄表 / 源码哈希、蓝方首 Ban Top-3、红方条件树；结算器先校验哈希，再逐手计算 Top-k。当前支持单局 5-Ban，详见 [docs/shadow_testing.md](shadow_testing.md)。

---

## 5. 文件

| 文件 | 内容 |
|---|---|
| `runs/agent_kpl_v3/agent.json` | 最终配置、权重、指标、部署 BC 说明 |
| `runs/agent_kpl_v3/policy_ppo.pt` | PPO 检查点 |
| `runs/agent_kpl_v3/policy_bc.pt` | 研究 BC 检查点（2026 留出） |
| `runs/bc_kpl_full/policy_bc.pt` | 部署 BC（全历史，供 forward shadow） |
| `reports/blend_phase_tuning.json` | 分阶段权重与 H2 测试 |
| `reports/expert_phase_blend_full.json` | 完整 2026 专家一致性 |
| `reports/eval_phase_blend_ind.json` | BO7 + 独立裁判 |
| `web/` + `scripts/draft_server.py` | 交互式 BP 页面 |

---

## 6. 边界

- H2 留出只有 11,980 个决策，Top-3 的 95% CI 约 ±0.8 个百分点；“+2.0”是点估计，不是绝对结论。
- 胜率 CI 仍跨 0.5，不能说“真实比赛更强”。
- 完整 2026 数字包含 H1 调参期，不能当作纯留出。
- 部署 BC 用了 2026 全部历史，**不能**再用 2026 评估；只能用于 forward shadow / 下一场比赛。
- 当前 UI 是单局 5-Ban；BO7 全局 BP 在环境与评估中支持，UI 尚未接入。
