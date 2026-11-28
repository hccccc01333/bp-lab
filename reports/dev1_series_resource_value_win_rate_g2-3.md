# 发展 1：全局 BP 资源价值

数据：3102 个 game（每系列 game_index≥2），1586 个系列；英雄强度 = 91m `赛事` bracket 的 `win_rate`，as-of 系列开赛日（严格早于）。

| 变量 | β | cluster SE | 系列 bootstrap 95% CI |
|---|---:|---:|---|
| budget_z | +0.02390 | 0.00978 | [+0.00393, +0.04231] |
| elo_100 | +0.06152 | 0.00550 | [+0.05197, +0.07245] |
| blue_is_team1 | +0.00635 | 0.01784 | [-0.02948, +0.03979] |
| game_index | +0.19122 | 0.00501 | [+0.18170, +0.20112] |
| score_diff | +0.03930 | 0.00819 | [+0.02310, +0.05606] |

预算差原始 SD = 0.607；β 按 1 SD 标准化。

## 安慰剂

- A（跨英雄置换强度）：mean -0.00091, 95% [-0.01974, +0.01915], two-sided p = 0.025
- B（同等大小的随机剩余集）：mean -0.00027, 95% [-0.01794, +0.01404], two-sided p = 0.008

**判定：OUTSIDE placebo band**

复现：`python scripts/dev1_series_resource_value.py --metric win_rate --boot 1000 --placebos 120`
