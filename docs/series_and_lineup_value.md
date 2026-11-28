# 大场单位修正 + 91m 阵容价值验证

> 2026-11-18。两个研究提出的方向：把评估单位改成大场；用 91m 对位胜率做阵容价值。

## 一、大场（series）单位修正

### 数据事实
- 数据是 BO1/3/5/7，一个大场（match_id）才是一"局"比赛。
- test 2026-10：41 大场、165 game、3300 BP 手。

### Step 1: series bootstrap 重算 CI — 假设被证伪
```
ban:  hand CI 宽 0.047 → series CI 宽 0.056 (×1.19)
pick: hand CI 宽 0.049 → series CI 宽 0.046 (×0.94)
```
系列内相关低，手级 bootstrap 没虚高样本量。统计单位不是问题。

### Step 2: 显式跨局特征 — 负结果
比分/game_no/已用池/前局胜负 + 候选 used 标记（11 维）接入 selector：
ban −0.67pp CI[−1.65,+0.27]，pick +0.42pp CI[−0.38,+1.20]。跨局信息已在 base logits。

### Step 3: adaptation 全 2026 扩大验证 — 显著 ⭐
Oct 子集（26 series）CI 跨 0 是样本不足。扩大到全 2026（338 series）：
```
ban:  g1 0.517 → g2 0.529 → g3 0.564 → g4 0.599 → g5 0.609 → g6 0.635
      late-early +8.48pp CI [+6.13,+10.74]  ← 显著
pick: g1 0.583 → g2 0.561 → g3 0.547 → g4 0.531 → g5 0.521 → g6 0.506
      late-early −3.54pp CI [−5.76,−1.32]  ← 显著（反向）
```
ban 越来越可预测（fearless 池收窄 + 套路暴露），pick 越来越不可预测（后期临场）。
这是"大场才是一局"的硬证据：跨局状态真实影响 BP，且 base logits 已隐式捕捉。

## 二、91m 阵容价值

### 用户想法
91m 对位胜率"可以选双方十个"，给定我方 5 pick + 敌方 5 pick 得到巅峰千强阵容胜率。

### API 真相（关键）
UI 确实有 10 个槽（5/队 + 5 位置），但精确 5v5 组合查询返回 `allPickTimes=0`：
```
1v1: 364 局  2v2: 3 局  3v3/4v4/5v5: 0 局
15 个随机 5v5 组合（含 meta 英雄）: 0/15 有数据
```
payload 格式经反混淆确认正确（blueCamp/redCamp + {id,position}），是**真实数据稀疏**——
巅峰千强里 10 个特定英雄同时出现的组合极少重复。所以用户要的"精确 10 人阵容胜率"拿不到。

### 近似实现：5 个同分路 1v1 残差合成
`lineup_value = Σ_roles prior_residual_shrunk[my_hero, opp_hero]`
用 dense 的 124 英雄残差矩阵（去掉英雄强度 + 小样本收缩），133/133 KPL 英雄覆盖。

### 验证结果（null）
```
2026 (n=1451): AUC 0.5161 CI [0.4870, 0.5449]  ← 跨 0.5
test Oct (n=165): AUC 0.4932  ← 低于 0.5
五分位胜率非单调: 0.466 / 0.555 / 0.541 / 0.541 / 0.529
```
**91m 1v1 对位残差合成的阵容价值不能预测 KPL 胜负。**

可能原因：
1. 1v1 残差只固定同分路，其余 8 人随机——是边际对位，不是阵容级交互；
2. 91m 是当前版本快照，KPL 2026 跨多版本，matchup 信号漂移；
3. 5 个 1v1 简单相加丢失了组合协同/克制交互。
4. 之前 selector_v2_matchup 实验（91m 作特征）也无增益，与此一致。

### 仍有价值的部分
- 91m 对位残差是**真实、大样本**的巅峰千强信号（如盾山 vs 张飞 59.1%, n=1839），
  在同伴/对手维度是可靠的领域知识。
- 但它作为"阵容胜负预测器"或"BP 决策信号"在当前设定下无效——和所有 prior 结果同源。

## 结论（两层）

1. **大场适应是真实的**：338 大场确认 ban/pick 随 game 序显著反向变化。这是本项目
   第一个在正确大场单位上显著的结构性发现。
2. **91m 阵容价值 null**：精确 10 人查不到（数据稀疏），1v1 合成近似无预测力。

## 产物
```
scripts/series_level_ci.py              -> reports/series_level_ci.json
scripts/crossgame_features.py           -> reports/crossgame_features.json
scripts/series_adaptation.py            -> reports/series_adaptation.json
scripts/series_adaptation_2026full.py   -> reports/series_adaptation_2026full.json
scripts/lineup_value_91m.py             -> reports/lineup_value_91m.json (partial)
```
