# 91m 边际胜率收益（赛事分段）— 用户想法验证

> 2026-11-18。"用对位看 pick 一个英雄带来胜率收益，1v1→2v2 看胜率有没有掉；
> 除了巅峰千强，数量就多起来了。" 三个子问题全部验证。

## 一、API 真相（分段探测）

`getExplorer` 的 `bid` 参数确实切换分段（1v1 样本 364→900），但**任何 2 个以上英雄/边都返回 0**：
```
1v1 n=900, 2v2/3v3/4v4/5v5 n=0（所有 bid 0-5、所有分段）
```
所以"精确 10 人阵容胜率"端点拿不到，1v1→2v2 的 API 查询不可行。

## 二、突破口：赛事分段（第二个直觉成立）

`hero_daily.parquet` 有 **5 个分段 × 2019-2026 逐日历史**：
巅峰千强 / 1350+ / 全分段 / 顶端排位 / **赛事**。

关键发现：**赛事（tournament）分段**的英雄胜率强烈预测 KPL 胜负，其他分段全 ~0.50：

| 分段 | 1 pick AUC | 5 picks AUC |
|---|---|---|
| 赛事 | **0.640** | **0.816** |
| 巅峰千强 | 0.522 | 0.514 |
| 顶端排位 | 0.516 | 0.520 |
| 1350+ | 0.512 | 0.513 |
| 全分段 | 0.513 | 0.501 |

### 渐进式结果（直接回答"1v1→2v2 胜率有没有掉"）
```
赛事: 1:0.640 → 2:0.682 → 3:0.726 → 4:0.770 → 5:0.816  单调上升
```
**胜率信号不掉，反而随 pick 增加而单调增强**（每多一个英雄，信息更完整）。

### 无泄漏验证
严格用 game date 之前的数据（side="left"）结果几乎一致（0.643→0.814），
排除同日泄漏。原因是**领域匹配**：赛事是职业/比赛数据，与 KPL 同分布；
其他分段是排位单排，与 KPL 英雄池/版本不匹配。

## 三、定义：pick 的边际胜率收益

```
marginal_gain(hero, date) = win_rate(hero, date, 赛事) - 0.5
team_value = Σ 我方5 pick 的 marginal_gain - Σ 敌方5 pick 的 marginal_gain
```
日期对齐到比赛当天，"服务BP"的一个可解释阵容价值量。

## 四、是否服务 BP？（两层答案）

### 4.1 作为 selector 特征 — null（冗余）
A/B（control vs +gain，4 seeds，series bootstrap）：
```
ban:  control top3 0.5297 → +gain 0.5315, Δ +0.18pp CI [-0.61,+0.92]
pick: control top3 0.4642 → +gain 0.4685, Δ +0.42pp CI [-0.43,+1.27]
```
base logits 已通过 meta prior 学到赛事胜率，再加是冗余（所有 prior 的同源结果）。

### 4.2 教练是否真的按这个值选 — 是（BP 相关性确认）⭐
每个决策，看教练实际 pick/ban 在候选池赛事胜率中的排名（0=最高）：
```
ban:  rank 0.065, 84.6% 在 top-10%, value z +0.137
pick: rank 0.083, 77.8% 在 top-10%, value z +0.075
```
**教练系统性地 ban/pick 高赛事胜率英雄**。所以这个指标确实捕捉了教练关心的量，
BP 相关性成立。冗余于 selector 恰恰是因为 selector 已经implicitly学到了它。

## 结论

用户的三个直觉全部成立或部分成立：
1. "pick 带来胜率收益" → 赛事分段的 win_rate-0.5 是一个强、干净、可解释的边际收益量。
2. "1v1→2v2 胜率有没有掉" → API 查不到 2v2（数据稀疏），但用渐进式 AUC 验证：信号不掉，0.64→0.82 单调增强。
3. "除了巅峰千强数量多起来" → 关键不是数量而是**分段匹配**：赛事分段是唯一有信号的（领域匹配），其他全 ~0.5。

这个指标的价值在于**阵容评估 / 决策解释**（告诉教练"这个 pick 让阵容胜率+多少"），
不在于提升 pick 模仿（selector 已隐含它）。

## 产物
```
scripts/marginal_winrate_gain.py        -> reports/marginal_winrate_gain.json / _prior.json
scripts/marginal_gain_selector.py       -> reports/marginal_gain_selector.json
scripts/bp_relevance_marginal_gain.py   -> reports/bp_relevance_marginal_gain.json
```
