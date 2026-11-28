# 预注册协议：selector 训练窗口长度扫描（2026-11-19）

> 状态：**预注册部分写定后已运行**；结果见
> [reports/selector_window_sweep_results.md](../reports/selector_window_sweep_results.md)。
> 以下设计与判定规则均为运行前写定，未事后修改。基于 `reports/selector_window_ablation.md` 的正面发现
> （全历史比部署短窗口 Top-3 低 2.85pp / ban 3.52pp），该报告明确写「最优窗口长度未细调」。
> 本轮只回答一个问题：**在近期侧，窗口多长最好？**

## 1. 问题与判定边界

- 问题：固定 test=2026-10，训练窗口结束日统一为 2026-08-01，
  只变窗口起点（1 / 2 / 3 / 6 个月 / 全历史），selector Top-3 是否随窗口长度变化？
- 主对比：**M2（2 个月）− M1（1 个月）**。Δ>0 且配对 cluster bootstrap CI 下界>0
  记为正向证据；否则记为未观察到增益。M3/M6/FULL 为探索性诊断。
- 这是**研究性窗口选择，不是部署变更**：即使正向，也必须在 2026-11 forward OOS
  上重新冻结验证后才能考虑替换 v29np；本轮不改部署。

## 2. 固定集与数据

- 冻结 base logits cache：`runs/selector_v25_cache_fullhist.pt`
  （split 键：train 2024-10-01..2026-08-01，val 2026-09-01..10-01，test 2026-10-01..11-01）。
  cache 内 logits 由冻结 v12/v9 策略逐行计算，不随训练窗口变化 → 可按行日期过滤复用。
- 行构造完全沿用 `scripts/selector_window_eval.py`：v29np 配置
  （wide 候选池 + 分路构成 + drop player；pick=MaskedMLP，ban=SetAttentionRanker）。
- test 固定为 2026-10 年度总决赛（pick 1,650 决策，ban 同批），两臂完全一致。
- ban 阶段 train 行做时间分层降采样到 12,000（沿用既有协议控制 O(n²) 成本）；pick 用全量。

## 3. 臂（窗口起点，结束统一 2026-08-01）

| 臂 | 训练窗口 | 说明 |
|---|---|---|
| **M1** | 2026-07-01 .. 2026-08-01 | 与部署短窗口等长（1 个月）的近期对照 |
| **M2（主）** | 2026-06-01 .. 2026-08-01 | 2 个月 |
| M3 | 2026-05-01 .. 2026-08-01 | 3 个月 |
| M6 | 2026-02-01 .. 2026-08-01 | 6 个月 |
| FULL | 2024-10-01 .. 2026-08-01 | 全历史（既有 negative 对照） |

- 2 seeds（42/43）+ 概率集成；训练超参完全沿用 `selector_window_eval.py`
  （epochs=200、patience=50、lr=1e-3、wd=1e-3）。
- 唯一变量是训练窗口起点；候选池、base logits、val/test、超参、seed 全部不变。
- 指标：Top-1 / Top-3；配对差与 95% CI 按 v27 的 `paired_delta`（决策级配对 bootstrap，
  与既有窗口消融同口径；非大场聚类，属已知局限）。

## 4. 边界与限制

1. M1 的结束日是 2026-08-01，而**已部署 v29np 实际窗口是 2026-08-01..09-01**（8 月），
   两者等长但不同月；因此 M1 只是「等长近期对照」，不能直接当部署分数复现。
   若要与部署正面对比，需另跑 8 月窗口臂（需另一份 cache）。
2. 本轮只扫描"连续窗口长度"，不做指数衰减、patch 对齐（属后续实验）。
3. 旧 base cache 的先验特征（rel/meta）由冻结策略与滚动统计产生；按行日期过滤不改变
   每行的特征值，因此窗口过滤无前视偏差。
3b. 本机没有 `prematch_games_raw.jsonl`（源数据未随仓库提供）。v29np 在行构造后执行
   `drop_player`，20 维玩家池特征不进入模型；base logits 已固化在 cache 中。
   因此用**空 raw jsonl** 构造玩家上下文与用真实玩家上下文，对最终训练行等价。
4. 10 月单一 test 时窗；正向结果仍是研究证据，不是泛化到 11 月的证明。

## 5. 产物与复现

```
docs/selector_window_sweep_protocol.md
scripts/experiment_selector_window_sweep.py
reports/selector_window_sweep_results.md / .json
```

```bash
.venv_llm\Scripts\python.exe scripts/experiment_selector_window_sweep.py --phases pick
.venv_llm\Scripts\python.exe scripts/experiment_selector_window_sweep.py --phases ban
```
