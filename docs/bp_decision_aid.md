# BP 决策辅助：赛事边际胜率收益 → 可解释候选排序

> 2026-11-19。把上一轮验证的"赛事分段边际胜率收益"做成实战工具。

## 一、模型（已校准）

```
V = Σ 我方英雄胜率增益 − Σ 敌方英雄胜率增益
P(胜) = sigmoid(−0.081 + 4.509 · V)
```

- 胜率增益 = 赛事分段 win_rate − 0.5（严格用比赛日前一天数据，无同日泄漏）
- 小样本收缩：`wr_shrunk = (wr·pick_rate + 0.5·k)/(pick_rate + k)`, k=0.05
- Test 2026-10: **AUC 0.8008**, Brier 0.1783（165 games）
- 加入 91m 对位残差：coef −0.008, **AUC 完全不变** → 对位信息冗余，主信号就是英雄胜率

## 二、关键诊断（避免误用）

### 信号的时效性是 1 天（重要限制）
```
lag 1 (D-1): AUC 0.811
lag 2 (D-2): AUC 0.557
lag 3+:      ~0.50-0.58
```
**信号在 1 天后几乎完全衰减**。30 天滚动更差（AUC 0.54）。所以：
- 决策辅助必须用**最新一天**的数据，不能用滚动平均
- 从数据看不出是"版本/x 天窗口"还是日期语义，但严格用 D-1 是实盘唯一合理口径
- 验证：赢方英雄在 D-1 的平均 win_rate 0.561，输方 0.481，但只有 5.6% 恰好=1.0 → 不是单局泄漏

### 数据陷阱（已修）
- 赛事逐日数据每天局数很少，`win_rate=1.0` 常来自 1 局（pick_rate≈0.008）
- 需要收缩 + 最小 pick_rate 过滤（0.02），否则排序 top 全是噪声英雄
- **pivot 列对齐 bug**：win_rate/pick_rate 两个 pivot 列数不同（130 vs 132），必须 reindex 对齐，否则增益错乱（曾出现 +40pp 的假值）。已修。

## 三、工具产出

`scripts/bp_decision_aid.py`：`LineupAid` 类
- `set_date(date)` — 设置比赛日（自动取 D-1）
- `gain(hero)` — 收缩后的胜率增益，样本不足返回 None
- `win_rate(my, opp)` — 当前阵容的预估胜率
- `rank(my, opp, pool, excluded)` — 候选按边际增益排序，返回 `(英雄, 增益pp, wr增益)`

示例（2026-10-15 EDG.M vs AG 系列）：
```
pick1: base 0.480 | 空空儿+18.2  元流之子+15.6  周瑜+13.9  影+11.2  墨子+11.2
pick5: base 0.721 | 空空儿+12.5  元流之子+10.9  周瑜+9.8  ...   (衰减到 ~2pp)
```
增益随 pick 数单调衰减——sigmoid 饱和效应：阵容越强，单个 pick 的边际收益越小。

## 四、教练对齐验证（全 825 个 pick）

| pick 顺位 | n | rank_pct (0=best) | top-10% 率 | top-25% 率 |
|---|---|---|---|---|
| 1 | 164 | 0.344 | 0.299 | 0.463 |
| 2 | 162 | 0.507 | 0.093 | 0.259 |
| 3 | 163 | 0.539 | 0.086 | 0.190 |
| 4 | 151 | 0.490 | 0.106 | 0.291 |
| 5 | 148 | 0.476 | 0.142 | 0.304 |

**首 pick 对齐明显**（教练 30% 选 aid top-10，rank 0.344），后续 pick 接近随机。
解读：这个指标捕捉的是"当前最强的英雄"，吻合首 pick 逻辑；后续 pick 依赖
阵容补全/分路需求/针对性，单一胜率指标不覆盖。37/825 (4.5%) 教练 pick 因
样本不足被过滤。

## 五、结论与定位

这个工具**可以用作首 pick / BP 前段的决策辅助与解释**（"选这个英雄，阵容预估胜率+Xpp"），
但不能覆盖完整 BP 决策。它是**阵容评估器**，不是 pick 模仿器（模仿已被 selector 覆盖）。

真正的能力边界：
1. 只在首 pick 有教练级对齐；
2. 信号是 1 天时效的——必须每天更新，且只能作为"最新职业局强势英雄"参考；
3. 对位残差在这个口径下无增益——不要往里加对位。

## 产物
```
scripts/calibrate_lineup_win.py      -> data/models/lineup_win_model.json, reports/lineup_win_calibration.json
scripts/tune_shrink_k.py             -> reports/k_tuning.json
scripts/bp_decision_aid.py           -> reports/bp_decision_aid_demo.json
scripts/validate_bp_aid.py           -> reports/validate_bp_aid.json
scripts/bp_decision_aid_rolling.py   -> (30d rolling 对照，AUC 0.54，不采用)
docs/marginal_winrate_gain.md        -> 上游信号验证
```
