# 发展 1：全局 BP 资源价值

数据：3634 个 game（每系列 game_index≥2），1220 个系列；英雄强度 = 91m `赛事` bracket 的 `win_rate`，as-of 系列开赛日（严格早于）。

| 变量 | β | cluster SE | 系列 bootstrap 95% CI |
|---|---:|---:|---|
| budget_z | +0.03525 | 0.00810 | [+0.01844, +0.05259] |
| elo_100 | +0.03019 | 0.00445 | [+0.02174, +0.03882] |
| blue_is_team1 | +0.07039 | 0.01938 | [+0.03304, +0.10550] |
| game_index | +0.13645 | 0.00372 | [+0.12943, +0.14342] |
| score_diff | -0.00028 | 0.00781 | [-0.01536, +0.01723] |

预算差原始 SD = 0.645；β 按 1 SD 标准化。

## 安慰剂

- A（跨英雄置换强度）：mean -0.00097, 95% [-0.01626, +0.01244], two-sided p = 0.000
- B（同等大小的随机剩余集）：mean -0.00046, 95% [-0.02219, +0.01861], two-sided p = 0.007

**判定：OUTSIDE placebo band**

复现：`python scripts/dev1_series_resource_value.py --metric win_rate --boot 1000 --placebos 150`
