# 91m 高分对位矩阵

> 91m `getExplorer` 提供**同分路 1v1 对位**的聚合样本和胜率，不是单局
> 10 人 BP。它适合做 matchup prior，不能替代 Camp 的完整阵容数据。

## 1. 接口

```text
POST https://api.91m.top/hero/app?type=getExplorer&gameType=wzry
form: extraData={"blueCamp":[{"id":A,"position":p}],
                 "redCamp":[{"id":B,"position":p}]}
```

- position：对抗路 0、中路 1、发育路 2、打野 3、游走 4；
- 返回 `allPickTimes`、`campWinTimes_1/2`、`campWinRate_1/2`；
- A→B 与 B→A 样本不同，必须双向合并；
- mirror（同英雄）不支持。

## 2. 当前结果（partial matrix）

- 有向对位行：2,585；
- 覆盖：对抗路 926、中路 868、发育路 506、打野 153、游走 0（游走还在爬）；
- 对抗路 `n>=100` 561 对，中路 475 对，发育路 394 对，打野 149 对。

所举例子已经能验证：

| 对位 | 合并样本 | 嫦娥方胜率 |
|---|---:|---:|
| 嫦娥 vs 沈梦溪（中路） | **6,911** | **44.54%** |
| 海月 vs 女娲（中路） | 2,843 | 47.52% |

也就是说，高分段大盘里嫦娥打沈梦溪确实偏弱，沈梦溪方向约 **55.5%**。  
这不是 KPL 的 1–2 局 0%，而是 6,911 局高分段样本。

## 3. 怎么用

- 输出 `prior[role, A, B] = combined_win - 0.5`；
- 用 empirical-Bayes shrinkage 处理小样本；
- 作为 selector 的 matchup 特征，或 v12 的推理时先验；
- 不直接当硬规则，不替代完整阵容/选手/版本特征。

## 4. 边界

- 1v1 只固定同分路，其他 8 个英雄仍在变；它是**调整后的边际对位**，不是纯因果 1v1；
- 高分段玩家会选熟练英雄，存在 mastery 选择偏差；
- 当前 `getExplorer` 的完整 5v5 阵容 payload 仍返回 0 局，组合/阵容级数据还要另找接口或从 Camp BP 估；
- 游走位数据尚未完成；
- 这是聚合数据，没有单局胜负/日期/MMR，不能直接做时间外验证。

## 5. 产物

```text
data/processed/91m/matchup_raw/matchups_*.jsonl
data/processed/91m/matchup_matrix_partial.npz
reports/91m_matchups_partial.json
scripts/fetch_91m_matchups.py
scripts/build_matchup_prior.py
```
