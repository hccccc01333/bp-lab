# HoKDraftBench v0 — P1 Baselines (internal)
# HoKDraftBench v0 — P1 基线结果(内部)

> 状态 / Status: 内部基线运行,**不是公开排行榜,不代表数据集已发布**。
> Internal baseline run; **not a public leaderboard, no dataset release claimed**.
> 生成时间 / Generated: 2026-11-28T09:48:01.338310+00:00; harness protocol `kplbp-bench/0.1.0`; 本报告由 `scripts/run_hokdraftbench_v0.py` 生成。
> 扩展运行 / Extended run: 本报告为早期 2-seed / 受限候选池快照;4-seed 全手数 T01/T02/T03 与 P2 稳健性结果见 [深度报告](HoKDraftBench_v0_deep.md)。

## 口径 / Scope

- 任务:T01 下一手 Ban、T02 下一手 Pick;均为 **Public leaderboard track** 的行为保真度任务。
- 数据:`data/processed/games.parquet` + `heroes.parquet`,严格时间留出 `test = 2026-10`,as-of 快照 lag ≥ 2 天;逐手顺序按 `build_sequence` 模板重建。
- 基线:`uniform_legal` / `meta_prior` / `recent_window_prior` / `coach_imitation_surrogate`(**非部署 selector**)。
- 判定:配对差按 series 聚类 bootstrap;CI 下界 > 0 才算稳健。绝对 Top-1/Top-3 只在同一协议内可比。
- 禁止解读:这些数字**不能**写成胜率提升、阵容更强或超越教练。

## 结果 / Results

### T01 Next-Ban Prediction / 下一手 Ban 预测

- 决策数 / decisions: **213** (series 37, leagues 1); seeds [42, 43]; split `test`; snapshot lag 2d
- 以下数值均为**行为保真度**(与教练动作一致率),不是胜率或决策质量。

| algorithm | Top-1 | Top-3 | NLL | ECE | surrogate |
|---|---:|---:|---:|---:|---|
| `uniform_legal` | 0.0000 | 0.0530 | 4.7654 | 0.0085 | no |
| `meta_prior` | 0.0964 | 0.2048 | 4.5881 | 0.0798 | no |
| `recent_window_prior` | 0.1976 | 0.3904 | 3.4443 | 0.1167 | no |
| `coach_imitation_surrogate` | 0.1229 | 0.2337 | 4.1285 | 0.0710 | yes |

配对聚类 bootstrap vs `uniform_legal`(按 series 聚类,5000 次):

| algorithm | ΔTop-3 | 95% CI | ΔNLL | 95% CI |
|---|---:|---|---:|---|
| `meta_prior` (seed 42) | 0.1670 [0.1093, 0.2243] | -0.1876 [-0.2192, -0.1549] |
| `recent_window_prior` (seed 42) | 0.3346 [0.2472, 0.4218] | -1.3065 [-1.4334, -1.1705] |
| `coach_imitation_surrogate` (seed 42) | 0.1702 [0.1118, 0.2292] | -0.6632 [-0.8420, -0.4685] |
| `meta_prior` (seed 43) | 0.1468 [0.0645, 0.2353] | -0.1674 [-0.2273, -0.1165] |
| `recent_window_prior` (seed 43) | 0.3208 [0.2400, 0.4057] | -1.2713 [-1.4365, -1.1035] |
| `coach_imitation_surrogate` (seed 43) | 0.1774 [0.0935, 0.2660] | -0.5812 [-0.8701, -0.2847] |

产物 / artifacts: `hokdraftbench_v0/` (report + per-decision CSV + summary CSV)。

### T02 Next-Pick Prediction / 下一手 Pick 预测

- 决策数 / decisions: **187** (series 37, leagues 1); seeds [42, 43]; split `test`; snapshot lag 2d
- 以下数值均为**行为保真度**(与教练动作一致率),不是胜率或决策质量。

| algorithm | Top-1 | Top-3 | NLL | ECE | surrogate |
|---|---:|---:|---:|---:|---|
| `uniform_legal` | 0.0052 | 0.1013 | 4.7467 | 0.0035 | no |
| `meta_prior` | 0.0545 | 0.1065 | 4.6059 | 0.0372 | no |
| `recent_window_prior` | 0.0649 | 0.2182 | 3.6890 | 0.0144 | no |
| `coach_imitation_surrogate` | 0.0857 | 0.2052 | 4.3929 | 0.0420 | yes |

配对聚类 bootstrap vs `uniform_legal`(按 series 聚类,5000 次):

| algorithm | ΔTop-3 | 95% CI | ΔNLL | 95% CI |
|---|---:|---|---:|---|
| `meta_prior` (seed 42) | 0.0266 [-0.0466, 0.1004] | -0.1482 [-0.1920, -0.1087] |
| `recent_window_prior` (seed 42) | 0.1502 [0.0825, 0.2163] | -1.1092 [-1.1834, -1.0281] |
| `coach_imitation_surrogate` (seed 42) | 0.1300 [0.0348, 0.2331] | -0.3985 [-0.5831, -0.1945] |
| `meta_prior` (seed 43) | 0.0026 [-0.0657, 0.0745] | -0.1475 [-0.1794, -0.1177] |
| `recent_window_prior` (seed 43) | 0.0874 [0.0275, 0.1493] | -0.9993 [-1.1092, -0.8743] |
| `coach_imitation_surrogate` (seed 43) | 0.0980 [0.0252, 0.1745] | -0.3377 [-0.5279, -0.1319] |

产物 / artifacts: `hokdraftbench_v0/` (report + per-decision CSV + summary CSV)。

## 边界 / Boundaries

- 公开层只有行为保真度标签;没有独立胜负标签,因此不设胜率榜。
- `coach_imitation_surrogate` 是透明替身,不是部署模型;部署 v29np 在统一协议下 `pending_reproduction`(缺外部玩家池特征与训练口径)。
- 候选池、as-of 日期、split、seed 与 manifest 全部写入逐次 JSON;绝对值跨池不可比。
- 数据授权状态仍为 `TBD / 需确认`;本运行只在本地数据上完成,不对外发布数据或提交入口。

协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。
