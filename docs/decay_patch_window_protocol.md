# 预注册协议：时间衰减 / patch 对齐窗口（2026-11-20）

> 状态：**运行前写定**。承接 `reports/selector_window_sweep_results.md`：硬截断窗口
> 1–3 个月是 plateau、6 个月+显著更差；本协议换两种机制，看能否拿到硬截断拿不到的增益。

## 1. 问题

1. **指数时间衰减**：不再硬截断，用全历史（至 2026-08-01）+ 半衰期权重，
   是否优于等长的硬截断 1 个月窗口？
2. **patch 对齐窗口**：硬截断切在月中（07-01），若改从真实版本变更日起算，
   是否优于同长度的月中窗口？

## 2. 固定集与管线

- 完全复用 `docs/selector_window_sweep_protocol.md` 的固定集与行缓存
  `runs/_window_sweep_rows.pt`：base logits cache = fullhist，val=09→10，test=2026-10，
  v29np 行构造（wide + 分路构成 + drop player），2 seeds（42/43）概率集成。
- **本轮只做 pick 阶段**（MaskedMLP）；ban 的 attention 模型单轮 40 分钟，
  若 pick 出正向再单独预注册补跑。
- 唯一变量是训练样本的**权重/起止日**；候选池、base logits、超参、seed、test 全部不变。

## 3. 臂

| 臂 | 权重 / 窗口 | 说明 |
|---|---|---|
| M1 | 2026-07-01..08-01 均匀 | 硬截断基线（上轮 pick 44.97%） |
| M2 | 2026-06-01..08-01 均匀 | 硬截断对照 |
| **E30（主 1）** | 全历史，`w=0.5^(age/30d)` | 半衰期 30 天，约等于近期侧重 |
| E14 / E60 | 半衰期 14 / 60 天 | 探索性 |
| **P2（主 2）** | 2026-06-25..08-01 均匀 | patch 边界起算（06-25 有 16 个英雄改动），约 37 天 ≈ M1 |
| P3 | 2026-04-29..08-01 均匀 | 上一个 patch 边界起算，约 94 天 ≈ M3 |

- patch 边界来自 `data/processed/hero_version_changes.parquet`：按日期统计改动英雄数，
  ≥5 记为版本日；2026-08-01 之前最近的版本日为 07-23 / 06-25 / 04-29。
  P2 用 06-25（与 M1 长度最接近），P3 用 04-29（与 M3 长度最接近）。
- 加权训练：复制 `v27.fit_torch`，仅把 `listwise_loss` 改为按行权重归一化的加权 NLL；
  val loss 与 early stopping 不加权。其他超参与 v27 一致。

## 4. 指标与判定

- 指标：pick Top-1 / Top-3；配对差与 95% CI 用 `v27.paired_delta`（决策级 bootstrap，
  与既有消融同口径）。
- **两个主对比，各自独立判定**：E30 − M1、P2 − M1。
  Δ>0 且 CI 下界>0 记为正向；否则无证据。E14/E60/P3/M2 为探索性，不下结论。
- 即使正向也**不改部署**：需在 11 月 forward OOS 重新冻结验证（由并行子任务负责）。

## 5. 边界

- 半衰期与 patch 阈值（≥5 英雄改动）是先验设定的单一档，未做网格搜索；
  多档探索性臂不参与判定，避免多重比较。
- 全历史加权样本的 base logits 来自冻结策略，按行日期复用无前视偏差。
- 行缓存由空玩家上下文构造；v29np 丢玩家维度，等价性已在上一协议论证。

## 6. 产物与复现

`scripts/experiment_decay_patch_windows.py`、
`reports/decay_patch_windows_results.md` / `.json`。

```bash
.venv_llm\Scripts\python.exe scripts/experiment_decay_patch_windows.py
python -I scripts/report_decay_patch_windows.py
```
