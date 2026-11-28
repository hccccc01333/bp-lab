# 天元之翼反事实价值调查：最终结论

> 2026-11-21。本文汇总三条预注册路线的判定、数据产物与边界。
> 汇总图：`docs/figures/counterfactual_summary.png`。

## 用户诉求与修正

原始诉求：用天元之翼 `/battle` 的组合胜率做反事实标签，给 KPL BP agent 训练用。

执行中被指出两处实质问题并已修正：
1. 反事实不能只用成对胜率代理，要用真实的组合查询；
2. 天元之翼是当前版本数据，不能标注 2025 年对局（英雄可能已变动），只用 2026 近期赛事（挑杯 / 夏季赛 / 年总）。

进一步发现整队 10 人精确匹配不可行：589 场大盘完整阵容 vs 905 场 KPL 对局，9/10 重合 0 场。
`match/find` 组合上限实测：己方 2 人 779 场、己方 3 人 76 场、己方 2 vs 对方 1 为 77 场。
故采用己方 2-英雄组合胜率作为最小可用「阵容」单位。

## 三条路线判定

| 路线 | 结果信号 | 专家对齐 | 训练接入 |
|---|---|---|---|
| 成对分路胜率（`docs/agent_counterfactual_value_prereg.md`） | FAIL r=+0.0109 | FAIL 旧 A2=54.4% CI 含 0.5 | 未做 |
| 2-英雄组合 + 预测胜负（`docs/agent_combo_counterfactual_prereg.md`） | FAIL r=+0.0057 | PASS 旧 A2=53.8% | 未做 |
| 2-英雄组合 + 专家对齐（`docs/agent_combo_expert_alignment_prereg.md`） | — | PASS（去混杂） | FAIL Gate B |

### 路线 1：成对分路胜率

- 抓取 134 英雄 × 5 分路，40,206 行成对统计（中位样本远低于组合查询）。
- Gate A：A1 r=+0.0109，98.75% CI [−0.075, +0.111]，p=0.68；A2=54.4%，CI [0.492, 0.586]；A3 覆盖 100%。
- 判定 FAIL，关闭。诚实记录：点估计略优于设计师价值的 −0.0044，但 CI 跨零。

### 路线 2：2-英雄组合胜率 + 预测胜负

- 从 `match/find` 实抓 352 对英雄组合胜率，中位 3,409 场。
- 仅标注 2026 三赛事，27,866 行标签 / 864 局。
- Gate A：A1 r=+0.0057，CI [−0.084, +0.029]，p=0.89；A2=53.8%，CI [0.527, 0.553] PASS；A3 覆盖 35.9% FAIL。
- 决策级诊断（chosen advantage vs 胜负）：r=0.0108，p=0.42，仍无结果信号。
- 判定 FAIL，关闭。与项目既有发现一致：职业赛胜负几乎不由阵容决定（draft-only AUC≈0.52，设计师价值 r≈0）。

### 路线 3：2-英雄组合 + 专家对齐（去混杂）

旧 A2 通过可能是热度混杂，故提出未检验过的问题：控制英雄热度后，组合价值是否仍解释教练选择？

- D1 控制热度后截距 0.0979，CI [0.0948, 0.1052] PASS。
- D2 z_combo 与 z_pop 相关 −0.141（远低于共线阈值 0.90）PASS。
- D3 5,583 决策 / 864 局 PASS。
- 条件 logit 复核（完整选择集）：β_combo=0.090（SE 0.0193，z=4.65），β_pop=0.304。
- 判定 PASS：组合价值确实有超出热度的独立专家对齐信息。

随后按协议 Gate B 做配对训练（基线 vs 组合臂，唯一差异 `cf_combo_weight=0.3`，
120 updates × 16 episodes，seed 0，逐字段同配置）：

| 指标 | 基线 | 组合臂 | Δ | 98.75% CI | 判定 |
|---|---:|---:|---:|---|---|
| NLL | 4.410 | 4.466 | +0.056 | [0.022, 0.142] | FAIL（变差） |
| ECE | 0.135 | 0.118 | −0.017 | — | PASS |
| Top-3 | 0.157 | 0.154 | −0.24pp | [−0.61pp, −0.09pp] | PASS |

判定 FAIL，关闭。解读：Top-3（排序类、尺度无关）几乎不变，ECE 略改善，NLL 变差更像
logit 置信度尺度漂移，而非决策质量真的下降——但判据结果前写死，不做事后放宽。

## 数据资产（全部保留）

- `data/processed/tyzy_heroes.parquet` — 134 英雄站点元数据
- `data/processed/tyzy_pair_stats.parquet` — 40,206 行成对胜率
- `data/processed/tyzy_combo_winrates.parquet` — 352 对真实组合胜率（中位 3,409 场）
- `data/processed/combo_counterfactual_labels.parquet` — 27,866 行反事实标签
- `data/processed/tyzy_public_games.parquet` — 589 场含完整阵容的大盘对局（整队匹配可行性诊断）
- `src/kplbp/data/combo_value.py` — 组合价值模型（终局辅助 reward 用）
- `scripts/*.py` — 抓取、建标签、检验、配对训练、评估、画图全套可复现脚本

## 边界与禁止表述

- 大盘为巅峰赛，非职业赛；标签是当前版本统计代理，非因果结论。
- 组合胜率是己方 2 人的边际条件胜率，不控制对手，不是完整 10 人阵容。
- 标签上下文含队友终局信息，只能用于终局 reward / 离线诊断，不得作逐步监督（未来信息泄漏）。
- 不允许"超越教练 / 提升胜率"的说法；只允许"对齐当前版本专家决策"。
- 2025 年对局已全部排除（版本 / 英雄可能已变动）。

## 复现命令

```bash
python scripts/scrape_tyzy_stats.py
python scripts/build_counterfactual.py
python scripts/validate_counterfactual_signal.py
python scripts/scrape_tyzy_combos.py --top-n 30
python scripts/build_combo_counterfactual.py --min-partners 2
python scripts/validate_combo_signal.py
python scripts/validate_expert_alignment.py
python scripts/train_rl.py --config runs/ppo/main_bo7_seed0/train_config.json \
    --cf-combo-weight 0.0 --out runs/ppo/gateB_baseline_seed0
python scripts/train_rl.py --config runs/ppo/main_bo7_seed0/train_config.json \
    --combo-table data/processed/tyzy_combo_winrates.parquet \
    --cf-combo-weight 0.3 --out runs/ppo/gateB_combo_seed0
python scripts/evaluate_gate_b.py
python scripts/build_counterfactual_figures.py
```
