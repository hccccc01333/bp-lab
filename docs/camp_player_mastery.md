# Camp 玩家-对局表与绝活哥控制

> 从 Camp `battle_detail` 解析全部 10 名玩家、role、heroBehavior 和
> battleStats，建立隐私化的 player-game 表，用于把“玩家熟练度”与
> “英雄主效应”拆开。

## 1. 当前数据

脚本：`scripts/build_camp_player_roles.py`  
产物：`data/processed/camp_player_roles.parquet`

| 指标 | 数值 |
|---|---:|
| battle detail 文件 | 4,075 |
| 去重对局 | 3,786 |
| 玩家（hash） | 14,840 |
| player-game 行 | 38,685 |
| 英雄 | 133 |

字段包括：

- `game_key`：由时间/地图/20 个英雄哈希得到，用于跨玩家去重；
- `player_hash` / `role_hash`：SHA256 截断，不落原始 ID；
- `team` / `camp` / `won`；
- `hero_id` / `hero_name`；
- `career_win` / `career_loss` / `career_win_rate` / `career_avg_score`
  （`heroBehavior`，是抓取时的当前快照）；
- 局内：KDA、经济、英雄伤害、承伤、参团、MVP、评分、巅峰分。

## 2. 绝活哥污染

如果某玩家 80% 场次只玩一个冷门英雄，且胜率很高，raw hero win rate 会把
“玩家 mastery”误算成“英雄强度”。

当前 3,786 局样本里，满足 `hero_share >= 0.7 且 n >= 5` 的极端绝活哥为
**0 个**；排除前后英雄 raw win rate 变化为 0。  
但这不等于绝活哥不存在：14,840 个玩家平均只有 **2.5 局**，中位数 1 局；
`>=5 局` 的玩家只有 1,938 个，`>=10 局` 只有 361 个。  
样本深度仍然不足，不能按“当前样本 hero share”识别绝活哥。  
扩量策略已改成：对可见玩家每人最多抓 10 局，并 `--refresh-existing` 补深度；
否则只增加玩家数，player-hero mastery 仍然估不出来。

## 3. 建模原则

```text
logit P(win) =
  μ + side + patch
  + player_skill
  + player_hero_mastery
  + hero_main_effect
  + role_matchup(A,B)
  + duo_synergy(A,B)
  + trio_synergy(A,B,C)
```

- `player_skill`：巅峰分/整体胜率/近期状态；
- `player_hero_mastery`：该玩家该英雄的 career/历史场次与胜率；
- `hero_main_effect`：只用“同一玩家换英雄”和跨玩家交叉识别；
- 对 `hero_share` 高、样本少的绝活哥样本降权，不直接删除；
- 对稀疏格子做 empirical-Bayes shrinkage。

## 4. 局内数据边界

`battleStats` 是赛后数据，**不能作为赛前 BP 特征**：

- 可用于样本质量加权；
- 用于判断“英雄强”还是“玩家 carry”；
- 用于训练 outcome 模型时降噪；
- 不能用于线上推理。

`heroBehavior` 是抓取时快照，可能包含未来对局，不能直接当 as-of 特征；  
真正的 point-in-time mastery 必须从该玩家在目标日期之前的对局重建。

## 5. 下一步

1. Camp 巅峰 BP 从 2,104 扩到 10,000 局（低频、断点续爬）；
2. 每局同时保留 10 名玩家、heroBehavior、battleStats；
3. 建 as-of 玩家-英雄 mastery 表；
4. 用层级模型估 hero main / matchup / duo / trio；
5. 在 10 月 selector 上做外部验证。
