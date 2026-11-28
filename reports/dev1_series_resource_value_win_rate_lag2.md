# 发展 1：全局 BP 资源价值

数据：4886 个 game（每系列 game_index≥2），1586 个系列；英雄强度 = 91m `赛事` bracket 的 `win_rate`，as-of 系列开赛日（严格早于）。

| 变量 | β | cluster SE | 系列 bootstrap 95% CI |
|---|---:|---:|---|
| budget_z | +0.00627 | 0.01104 | [-0.01604, +0.02649] |
| elo_100 | +0.04213 | 0.00453 | [+0.03313, +0.05105] |
| blue_is_team1 | +0.10815 | 0.02196 | [+0.06357, +0.15005] |
| game_index | +0.11871 | 0.00435 | [+0.11043, +0.12724] |
| score_diff | +0.03596 | 0.00703 | [+0.02232, +0.05035] |

预算差原始 SD = 0.544；β 按 1 SD 标准化。

## 安慰剂

- A（跨英雄置换强度）：mean -0.00071, 95% [-0.01741, +0.01581], two-sided p = 0.443
- B（同等大小的随机剩余集）：mean -0.00059, 95% [-0.02106, +0.02071], two-sided p = 0.533

**判定：NO RESOURCE VALUE (inside placebo band)**

复现：`python scripts/dev1_series_resource_value.py --metric win_rate --boot 2000 --placebos 300`
