# KPL BP Agent v2：PPO + 职业 BC 先验

> 目标不是“预测教练”，而是做一个**能完成真实 BP、选择合理、并且在模拟器里站得住**的 agent。  
> v2 的核心改动：把纯 PPO 的 off-meta 策略与 KPL 职业对局的 BC 先验做**推理时 logit 融合**，再用 2026 留出集和独立裁判评估。

---

## 1. 为什么是融合，而不是纯 PPO 或纯 BC

| 策略 | 2026 专家 Top-1 | 2026 专家 Top-3 | vs Meta | 分路覆盖 | 问题 |
|---|---:|---:|---:|---:|---|
| 纯 PPO（v3，最终 phase） | 0.72% | 3.08% | 0.531 | 1.00 | 几乎完全 off-meta，职业选手不会这样选 |
| 纯 BC（KPL 2024-10–2025） | 13.07% | 22.62% | 0.516 | 0.68 | 像职业，但分路覆盖差、value margin -0.070 |
| **PPO + 0.5 × BC** | **13.97%** | **24.47%** | **0.531** | **1.00** | 胜率 CI 仍跨 0.5 |

- PPO 单独优化 draft value / 弱胜负模型，会选“价值高但人类不会选”的英雄。
- BC 单独模仿职业，能学到 meta 和 Ban 逻辑，但没有显式优化分路与阵容完整度。
- 两者 logit 相加后，PPO 提供局势/价值信号，BC 把动作拉回职业可选集合；覆盖率和价值没有丢。

融合公式：

```text
logits = (1 - w) * PPO_logits + w * BC_logits,  w = 0.5
```

两个策略使用同一英雄动作空间（124 个，`data/models/feature_spec_full.json`），因此 logit 可以直接相加。

---

## 2. 训练数据与切分

| 项 | 数值 |
|---|---:|
| 5-Ban 时代 KPL 对局 | 3,463 局 |
| 训练（< 2026） | 1,987 局 / 490 系列赛 |
| 2026 留出 | 1,476 局 / 352 系列赛 |
| 可完整回放（2026） | 340 系列赛 / 28,600 个决策 |
| 动作空间 | 124 英雄 |

回放规则：

- 真实 KPL 5-Ban 顺序：`B R B R` → 6 picks → `R B R B R B` → 4 picks。
- 全局 BP：同一队伍在系列赛前 6 局不能重复选择自己用过的英雄；Ban 每局重置。
- 无法完整回放的系列赛（缺 Ban / 全局 BP 冲突）整组丢弃，不做局部修补。

BC 训练集 **35,040** 个决策；模型为 hero-token MLP（hero embedding + 动态特征 + 全局上下文），25 epochs，验证集按系列赛切分。

---

## 3. 最终指标

### 3.1 2026 专家一致性（28,600 个真实决策）

| 指标 | Agent v2 | Meta 基线 | 频率基线 | 随机 |
|---|---:|---:|---:|---:|
| Top-1 | **13.97%** | 9.51% | 8.15% | 0.91% |
| Top-3 | **24.47%** | 16.99% | 17.99% | 2.72% |
| Log loss | **3.878** | 4.454 | 4.389 | 4.707 |
| MRR | **0.2465** | 0.1874 | 0.1746 | 0.0091 |

分阶段：

| 阶段 | Top-1 | Top-3 |
|---|---:|---:|
| 首轮 Ban（4 个） | **33.6%** | **46.6%** |
| 首轮 Pick（6 个） | 8.0% | 17.2% |
| 二轮 Ban（6 个） | 7.5% | 15.5% |
| 二轮 Pick（4 个） | **13.0%** | **26.6%** |

解读：

- 首轮 Ban 最可预测：版本强势英雄集中，agent 与职业一致率高。
- Pick 仍难：同样的局面有多个合理选择，职业内部也会分歧；Top-3 是更合适的指标。
- 二轮 Pick 的 Top-3 达到 26.6%，说明 agent 在后手针对/补位上有可用的判断。

### 3.2 模拟器对战（64 个 BO7 系列赛）

| 对手 / 裁判 | 系列赛胜率 | 95% CI | value margin | 分路覆盖 |
|---|---:|---|---:|---:|
| Meta / 训练裁判 | **53.1%** | [41.1%, 64.8%] | **+0.052** | 1.00 |
| Meta / 独立裁判 | **51.6%** | [39.6%, 63.4%] | **+0.052** | 1.00 |
| Value-greedy | **51.6%** | [39.6%, 63.4%] | **-0.007** | 1.00 |
| Random | 51.6% | [39.6%, 63.4%] | +0.363 | 1.00 |

- 对 Meta 的胜率点估计 > 50%，但 CI 跨 0.5，**不能声称统计显著更强**。
- 对 Value-greedy 基本打平（价值差 -0.007），说明它不是只靠“堆价值”赢。
- 覆盖率 1.00：每个阵容都补齐 6 个分路角色，没有出现“五个同位置”的退化阵容。

### 3.3 与旧版对比

| 版本 | 专家 Top-3 | vs Meta | vs Value-greedy | 备注 |
|---|---:|---:|---:|---|
| v1 PPO（120 updates，phase bug） | 4.9% | 0.500 | 0.531 | 覆盖 0.997，但严重 off-meta |
| v1 PPO + BC（旧 BC） | 26.5%* | 0.547 | 0.484 | *train-meta 口径 |
| **v2（最终 phase）** | **24.5%** | **0.531** | **0.516** | 干净环境，价值差更好 |

\* 旧版专家一致性用训练期 meta 特征；v2 使用部署口径（全量英雄表），数字不可直接对齐。

---

## 4. 复现

### 4.1 训练 BC

```bash
python scripts/train_bc_kpl.py \
  --epochs 25 --val-frac 0.1 --batch-size 128 --threads 2 \
  --out runs/bc_kpl_v2 --report reports/bc_kpl_v2_metrics.json
```

内存紧张时把 `--batch-size` 降到 64、`--threads` 降到 1；脚本每轮保存 `bc_last.pt`，可用 `--resume` 续训。

### 4.2 训练 / 微调 PPO

最终 PPO 在修复后的 phase 环境里做 100 updates 微调（分两块 50）：

```bash
python scripts/train_rl.py \
  --init-policy runs/ppo/v2_legacy_phase/policy_final.pt \
  --updates 50 --episodes 8 --eval-every 25 --eval-episodes 16 \
  --lr 1e-4 --prior-coef 0.1 --save-every 25 \
  --simulator-mode linear --out runs/ppo/v3_phase_ft

python scripts/train_rl.py \
  --init-policy runs/ppo/v3_phase_ft/policy_final.pt \
  --updates 50 --episodes 8 --eval-every 25 --eval-episodes 16 \
  --lr 1e-4 --prior-coef 0.1 --save-every 25 \
  --simulator-mode linear --out runs/ppo/v3_phase_ft2
```

> `v2_legacy_phase` 是修复 phase 特征前的主 PPO 检查点；最终策略在 correct-phase 环境中完成 100 updates 适配。  
> 从零训练可用 `python scripts/train_rl.py --updates 300 ...`，但需要更多时间，结果会不同。

### 4.3 评估

```bash
# 2026 专家一致性（部署口径）
python scripts/evaluate_expert.py \
  --policy runs/ppo/v3_phase_ft2/policy_final.pt \
  --policy2 runs/bc_kpl_v2/policy_bc.pt --blend-weight 0.5 \
  --meta-mode full --out reports/expert_v3ft2_blend_full.json

# BO7 对战 + 独立裁判
python scripts/evaluate.py \
  --policy runs/ppo/v3_phase_ft2/policy_final.pt \
  --policy2 runs/bc_kpl_v2/policy_bc.pt --blend-weight 0.5 \
  --episodes 64 --bo 7 --independent data/models/outcome_ensemble.joblib \
  --out reports/eval_v3ft2_blend_ind.json
```

### 4.4 交互式页面

```bash
python scripts/draft_server.py --port 8787
# 打开 http://127.0.0.1:8787
```

页面功能：

- 选择蓝/红方，与 agent 进行单局 5-Ban；
- 实时显示双方 Ban/Pick、当前阶段与回合；
- 当前回合给出 agent 的 Top-3 推荐与概率；
- 结束后显示阵容价值差与双方分路覆盖。

---

## 5. 边界与未解决问题

1. **胜率没有被证明**：CI 跨 0.5；独立裁判与训练裁判的点估计也不完全一致。可辩护的结论是“阵容价值/覆盖更高、专家一致性更高”，不是“真实比赛更强”。
2. **裁判仍是代理**：结果模型 AUC 约 0.61；它无法识别阵容克制、选手状态、临场指挥。任何“胜率”都只在该裁判内成立。
3. **Pick 预测天花板**：职业 Pick 受队伍风格、选手英雄池、训练赛信息影响；仅凭公开 BP 状态，Top-1 很难超过 15–20%。
4. **phase 修复**：旧版 PPO 的首轮 Pick 被错标为 Ban2；v2 已修复并用测试锁定（`tests/test_draft.py::test_phase_index_labels`）。旧结果只能作为历史对照。
5. **单局 UI**：页面目前是单局 5-Ban；BO7 全局 BP / 巅峰对决在环境与评估中支持，但 UI 尚未接入系列赛状态。
6. **数据与合规**：KPL 数据只读引用；营地数据只使用账号本人授权的公开可见对局，不发布玩家 ID/昵称。

---

## 6. 文件

| 文件 | 内容 |
|---|---|
| `runs/agent_kpl_v2/agent.json` | 最终 agent 配置与指标 |
| `runs/agent_kpl_v2/policy_ppo.pt` | PPO 检查点 |
| `runs/agent_kpl_v2/policy_bc.pt` | BC 检查点 |
| `reports/bc_kpl_v2_metrics.json` | BC 评估 |
| `reports/expert_v3ft2_blend_full.json` | 2026 专家一致性 |
| `reports/eval_v3ft2_blend_ind.json` | BO7 对战 + 独立裁判 |
| `web/` + `scripts/draft_server.py` | 交互式 BP 页面 |
