# 发展 1：全局 BP 资源价值

数据：4886 个 game（每系列 game_index≥2），1586 个系列；英雄强度 = 91m `赛事` bracket 的 `win_rate_residual`，as-of 系列开赛日（严格早于）。

| 变量 | β | cluster SE | 系列 bootstrap 95% CI |
|---|---:|---:|---|
| budget_z | +0.02704 | 0.01039 | [+0.00674, +0.04606] |
| elo_100 | +0.04138 | 0.00450 | [+0.03272, +0.05026] |
| blue_is_team1 | +0.10866 | 0.02224 | [+0.06437, +0.15183] |
| game_index | +0.11843 | 0.00441 | [+0.10975, +0.12674] |
| score_diff | +0.04408 | 0.00870 | [+0.02720, +0.06144] |

预算差原始 SD = 0.616；β 按 1 SD 标准化。

## 安慰剂

- A（跨英雄置换强度）：mean -0.00021, 95% [-0.01516, +0.01559], two-sided p = 0.000
- B（同等大小的随机剩余集）：mean -0.00081, 95% [-0.02144, +0.02102], two-sided p = 0.020

**判定：OUTSIDE placebo band**

复现：`python scripts/dev1_series_resource_value.py --metric win_rate_residual --boot 2000 --placebos 300`
