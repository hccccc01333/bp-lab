# 发展 1：全局 BP 资源价值

数据：4886 个 game（每系列 game_index≥2），1586 个系列；英雄强度 = 91m `赛事` bracket 的 `presence`，as-of 系列开赛日（严格早于）。

| 变量 | β | cluster SE | 系列 bootstrap 95% CI |
|---|---:|---:|---|
| budget_z | +0.00306 | 0.00920 | [-0.01509, +0.02110] |
| elo_100 | +0.04234 | 0.00448 | [+0.03353, +0.05119] |
| blue_is_team1 | +0.10810 | 0.02178 | [+0.06450, +0.14944] |
| game_index | +0.11872 | 0.00432 | [+0.11038, +0.12698] |
| score_diff | +0.03592 | 0.00699 | [+0.02216, +0.05026] |

预算差原始 SD = 0.768；β 按 1 SD 标准化。

## 安慰剂

- A（跨英雄置换强度）：mean -0.00004, 95% [-0.01561, +0.01705], two-sided p = 0.753
- B（同等大小的随机剩余集）：mean +0.00000, 95% [-0.01636, +0.02014], two-sided p = 0.733

**判定：NO RESOURCE VALUE (inside placebo band)**

复现：`python scripts/dev1_series_resource_value.py --metric presence --boot 2000 --placebos 300`
