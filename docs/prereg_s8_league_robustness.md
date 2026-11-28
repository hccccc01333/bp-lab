# 预注册：S8 — 近期窗口优势的跨赛事稳健性（结果前写定，轮 5）

> 冠军已在 2026-10 test 和 2026-11 forward 上成立，但两者都属同一赛事体系的不同月份。
> 本轴检验"近期频率 > 静态 meta"是否是跨赛事的普遍现象，还是年度总决赛/版本红利特有。

## 1. 设置

- 历史 `games.parquet` 的 2026 年四个赛事分别单独评测：
  `20260001`(569局)、`20260002`(183)、`20260003`(557)、`20260004`(165)；
- split=train（日期 < 2026-09-01，避免用未来数据），`--league-id` 过滤；
- sample=100000, seeds=42/43, n-boot=5000；
- 算法限定为**无训练泄漏**的频率类：`uniform_legal`, `meta_prior`,
  `recent_window_prior`, `team_conditional_recent`, `meta_prior_lagged_91m`；
- 输出 `reports/bench_leagues/`。

## 2. 假设与判据

**H1**：`recent_window_prior` 对 `meta_prior` 的 ΔTop-3 CI 下界 > 0 且 ΔNLL CI 上界 < 0
在**每一个**赛事都成立。若某个赛事失败 → 记录异质性，不得写成普遍结论。
**H2**：效应量（ΔTop-3）在四个赛事间方向一致；不设事后阈值。
**H3**：`meta_prior_lagged_91m` 不优于 `recent_window_prior`。

## 3. 边界

- 仍是教练动作一致率，不是胜率；不同赛事的赛制/版本不同，只允许方向性比较；
- 20260004 的 10 月部分与 test/forward 不独立，不作重复计数。
