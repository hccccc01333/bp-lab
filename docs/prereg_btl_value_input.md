# 预注册：BTL 英雄强度作为价值输入（结果前写定，轮 7）

> P3 已证明"换更强求解器"完全无效（CP-SAT 与 ILP 逐点相同）；唯一未关闭的杠杆是
> **代理价值的输入系数**。本轴用 Bradley–Terry–Luce 从历史**真实胜负**拟合英雄强度 β_h，
> 替换现有登场率系数，做只换输入的受控对照。

## 1. 拟合（严格无泄漏）

数据源 `data/processed/games.parquet`，只用 `date_str < min(train_cutoff, as_of−2d)` 的对局
（forward 评测下 cutoff = 2026-09-01）。模型：

```
logit P(team1 胜) = (θ_team1 − θ_team2)
                  + Σ_h β_h·[h ∈ team1 picks] − Σ_h β_h·[h ∈ team2 picks]
                  + γ·side(blue=+1/−1)
```

- L2 正则、时间半衰期 120 天（越近权重大）；
- 队伍效应 θ 与 position 必须联合估计，避免把强队误当成强英雄；
- 拟合只在 ctx 上做一次，确定性、CPU；记录有效样本数、β 范围与拟合耗时。

## 2. 新算法（新文件 `src/kplbp/bench/algo_btl.py`）

- `btl_hero_strength`：`softmax(β_h)` 作为 pick 先验，ban 端用 −β 或对称强度，
  平滑到近期窗口先验；`surrogate=True`。
- `btl_lineup`：与 `ilp_lineup` 相同的线性阵容目标与相同求解器，只把系数从 meta-rate
  换成 β_h；控制变量只能是系数来源。
- `btl_one_step`：与 `one_step_rosmo` 相同的单步 rollout 结构，只把价值换成 BTL 胜率
  `σ(Σβ 我方 − Σβ 对手)`；`surrogate=True`，caveat 标明代理价值。

## 3. 设置与判据

- forward 真实逐手 880 决策 × 4 seed，n-boot=5000，按系列赛聚类；
- 对照：`uniform_legal`, `meta_prior`, `recent_window_prior`, `ilp_lineup`, `one_step_rosmo`；
- 输出 `reports/bench_btl/`。

**H1（先验）**：`btl_hero_strength` vs `meta_prior` 的 ΔTop-3 CI 下界 > 0。
**H2（价值输入）**：`btl_lineup` vs `ilp_lineup` 的 ΔTop-3 CI 下界 > 0。
**H3（搜索）**：`btl_one_step` vs `one_step_rosmo` 的 ΔTop-3 CI 下界 > 0。
**H4（冠军）**：任何算法相对 `recent_window_prior` 的 ΔTop-3 CI 上界 ≤ 0。

## 4. 边界

- BTL 的 β 是从胜负学的**相关性强度**，受队伍/选手/版本混杂影响，虽有队伍效应仍非因果；
- 不是可信胜率模型，不做 OPE、不宣称上线收益；指标仍是与教练动作的一致率；
- 若 H2/H3 仍为负，正式关闭"在当前数据下升级价值输入"路线。
