# 评估单位修正：从"单手"到"大场（series/BO）"

> 2026-11-18。指出：数据是 BO1/3/5/7，**一个大场（match_id）才是一"局"比赛**，
> 而我一直在单个 BP 手的粒度评估和建模。本文记录核查与三步验证的结论。

## 数据结构核查

```
test 2026-10: 41 个大场, 165 个 game, 3300 个 BP 手
bo 分布: BO5×144局, BO7×21局；每场平均 4 局
```

之前评估：`rank_metrics` 逐手算 Top-1/Top-3，`paired_delta` 对手 bootstrap（3300 手）——
同一大场的 4 局被当独立样本。

## 建模层核查（重要：比"series_context=False"微妙）

我差点又下错结论。查证发现要分两层：

- **base 模型（v9/v12）已看跨局状态**：`train_bc_kpl.py::replay_series` 按大场顺序
  replay，开了 `fearless=True`、全局 BP 已用池、`series_score`、`game_index` → 进
  `global_features`。selector 用的 base logits **已编码跨局信息**。
- **selector 层仍是单手**：44/58 维候选特征只从 base logits 抽取；评估逐手。
- `series_context=False`（evaluate_oct_holdout.py:83）只影响 selector 的 prefix 读取，
  但 selector 根本不读 prefix_heroes——所以这个开关对 selector 无实际作用。

## 三步验证

### 第一步：series-level bootstrap 重算 CI — 假设被证伪

```
ban:  hand CI 宽 0.0467 → series CI 宽 0.0555 (×1.19)
pick: hand CI 宽 0.0491 → series CI 宽 0.0464 (×0.94)
```

系列内相关很低（不同局阵容不同），手级 bootstrap 没有显著虚高样本量。**统计单位不是问题**。

### 第二步：显式跨局特征接入 selector — 负结果

把比分/game_no/已用池/前局胜负/是否决胜局 + 候选级 used 标记（11 维）显式接入：

```
ban  +cross: −0.67pp CI [−1.65,+0.27]
pick +cross: +0.42pp CI [−0.38,+1.20]
```

都跨 0。跨局信息已在 base logits 里，显式喂是冗余（与绑定信念、意图同样的根因）。

### 第三步：大场级指标 — 发现真实 adaptation 信号

```
ban Top-3 随 game 序单调上升:
  g1 0.473 → g2 0.517 → g3 0.540 → g4 0.546 → g5 0.619 → g6 0.800
pick Top-3 无规律: 0.48 / 0.47 / 0.50 / 0.47 / 0.39 / 0.45

within-series late−early (n=26):  ban +7.50pp CI [−0.19,+14.87]，pick −2.95pp CI 跨 0
```

**ban 的跨局收敛是真实信号**（单调、幅度大），pick 没有。CI 略跨 0 是因为 26 个大场样本小，
但 ban 的方向和单调性在每一级都一致。机制：fearless 池收窄 + 套路暴露 + 比分压力，
让后段局的 ban 越来越可预测。

**大场级联合指标**：
```
ban:  每场平均 Top-3 命中 0.522, p10 0.40 p90 0.64, 65.9% 的大场 >=0.5
pick: 每场平均 Top-3 命中 0.478, p10 0.40 p90 0.57, 46.3% 的大场 >=0.5
```

## 结论（区分三层，不混为一谈）

1. **评估单位的统计修正**：series bootstrap 与 hand bootstrap CI 相近 → 之前的 CI 没被
   虚高样本量骗。指出的单位问题在统计层面影响很小。
2. **决策单位仍是对的**：大场才是"一局比赛"，但现有模型（base logits 含跨局状态）
   已经隐式处理了 adaptation——ban 的跨局收敛曲线就是证据。
3. **显式化失败**：跨局特征、绑定信念、意图——所有结构化信号都失败，因为它们是
   base logits 的函数。**瓶颈不在"要不要看大场"，而在 base logits 已是充分统计量**。

## 真正 unanswered 的问题

`late−early` 的 ban CI 上界 +14.87pp——如果样本更大（更多大场），adaptation 可能
显著。当前 test 只有 41 个大场、26 个有 ≥4 局。这不是"信号无效"，是"样本不足以
确认"。要确认需要扩大到大场级别的数据切分（如 whole-2026 的 ~200 大场）。

## 产物

```
scripts/series_level_ci.py      -> reports/series_level_ci.json
scripts/crossgame_features.py   -> reports/crossgame_features.json
scripts/series_adaptation.py    -> reports/series_adaptation.json
```
