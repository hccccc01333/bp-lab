# 发展 1：全局 BP 资源价值

数据：4886 个 game（每系列 game_index≥2），1586 个系列；英雄强度 = 91m `赛事` bracket 的 `win_rate`，as-of 系列开赛日（严格早于）。

| 变量 | β | cluster SE | 系列 bootstrap 95% CI |
|---|---:|---:|---|
| budget_z | +0.03077 | 0.00995 | [+0.01142, +0.04929] |
| elo_100 | +0.04137 | 0.00449 | [+0.03273, +0.05016] |
| blue_is_team1 | +0.10905 | 0.02222 | [+0.06434, +0.15242] |
| game_index | +0.11840 | 0.00442 | [+0.10967, +0.12671] |
| score_diff | +0.04520 | 0.00858 | [+0.02862, +0.06250] |

预算差原始 SD = 0.629；β 按 1 SD 标准化。

## 安慰剂

- A（跨英雄置换强度）：mean -0.00030, 95% [-0.01681, +0.01562], two-sided p = 0.000
- B（同等大小的随机剩余集）：mean -0.00097, 95% [-0.02218, +0.02053], two-sided p = 0.000

**判定：OUTSIDE placebo band**

复现：`python scripts/dev1_series_resource_value.py --metric win_rate --boot 2000 --placebos 300`
