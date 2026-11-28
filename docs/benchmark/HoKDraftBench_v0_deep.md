# HoKDraftBench v0 — Deep Evaluation (internal)
# HoKDraftBench v0 — 深度评测(内部)

> 状态 / Status: 内部基线运行,**不是公开排行榜,不代表数据集已发布**。
> 生成时间 / Generated: 2026-11-28T13:01:29.282249+00:00; harness `kplbp-bench/0.1.0`.
> 所有 Top-1/Top-3 与教练一致率均为**行为保真度**,不是胜率或决策质量。

## 口径 / Scope

- P1:T01/T02/T03,4 seed (42/43/44/45),test=2026-10,全手数,5000 次按 series 聚类 bootstrap。
- P2:T04 跨版本(按年桶 + forward train cutoff)、T05 跨联赛 LOTO(8 折,训练视图排除测试联赛)、T10 职业→大盘(真顺序 peak BP,pro 语料训练先验)。
- 判定规则:配对差 CI 下界 > 0 才算稳健;多重比较用 Holm 逐步下调 α;worst-group 护栏为总体下降 ≤1pp。
- 数据授权状态仍为 `TBD / 需确认`;本报告只陈述本地内部产物。

## P1 · T01 下一手 Ban / Next-Ban (4 seed)

运行数 / runs: 1;产物见 `reports\hokdraftbench_deep/`。

| algorithm | Top-1 | Top-3 | NLL | ΔTop-3 vs uniform | 95% CI |
|---|---:|---:|---:|---:|---|
| `uniform_legal` | 0.0000 | 0.0514 | 4.7709 | — |
| `meta_prior` | 0.0882 | 0.2125 | 4.5979 | 0.1597 [0.1418, 0.1770] |
| `recent_window_prior` | 0.1799 | 0.3812 | 3.4023 | 0.3183 [0.2883, 0.3467] |
| `coach_imitation_surrogate` | 0.1174 | 0.2431 | 4.1016 | 0.1866 [0.1661, 0.2068] |

- `uniform_legal` Top-3 across 4 seeds: mean 0.0514 SD 0.0000 range [0.0514, 0.0514]
- `meta_prior` Top-3 across 4 seeds: mean 0.2125 SD 0.0000 range [0.2125, 0.2125]
- `recent_window_prior` Top-3 across 4 seeds: mean 0.3812 SD 0.0000 range [0.3812, 0.3812]
- `coach_imitation_surrogate` Top-3 across 4 seeds: mean 0.2431 SD 0.0000 range [0.2431, 0.2431]
- seed 42: `meta_prior` ΔTop-3 0.1597 [0.1418, 0.1770] → robust (CI lower > 0)
- seed 42: `recent_window_prior` ΔTop-3 0.3183 [0.2883, 0.3467] → robust (CI lower > 0)
- seed 42: `coach_imitation_surrogate` ΔTop-3 0.1866 [0.1661, 0.2068] → robust (CI lower > 0)
- seed 43: `meta_prior` ΔTop-3 0.1597 [0.1426, 0.1769] → robust (CI lower > 0)
- seed 43: `recent_window_prior` ΔTop-3 0.3183 [0.2878, 0.3465] → robust (CI lower > 0)
- seed 43: `coach_imitation_surrogate` ΔTop-3 0.1866 [0.1661, 0.2060] → robust (CI lower > 0)
- seed 44: `meta_prior` ΔTop-3 0.1597 [0.1420, 0.1768] → robust (CI lower > 0)
- seed 44: `recent_window_prior` ΔTop-3 0.3183 [0.2882, 0.3470] → robust (CI lower > 0)
- seed 44: `coach_imitation_surrogate` ΔTop-3 0.1866 [0.1663, 0.2066] → robust (CI lower > 0)
- seed 45: `meta_prior` ΔTop-3 0.1597 [0.1422, 0.1772] → robust (CI lower > 0)
- seed 45: `recent_window_prior` ΔTop-3 0.3183 [0.2891, 0.3464] → robust (CI lower > 0)
- seed 45: `coach_imitation_surrogate` ΔTop-3 0.1866 [0.1666, 0.2073] → robust (CI lower > 0)

- `meta_prior`: CI lower 0.1418, Holm threshold 0.0167 → pass
- `coach_imitation_surrogate`: CI lower 0.1661, Holm threshold 0.0250 → pass
- `recent_window_prior`: CI lower 0.2878, Holm threshold 0.0500 → pass

## P1 · T02 下一手 Pick / Next-Pick (4 seed)

运行数 / runs: 1;产物见 `reports\hokdraftbench_deep/`。

| algorithm | Top-1 | Top-3 | NLL | ΔTop-3 vs uniform | 95% CI |
|---|---:|---:|---:|---:|---|
| `uniform_legal` | 0.0035 | 0.0701 | 4.7492 | — |
| `meta_prior` | 0.0417 | 0.0938 | 4.6150 | 0.0210 [0.0036, 0.0388] |
| `recent_window_prior` | 0.0694 | 0.2062 | 3.7140 | 0.1327 [0.1156, 0.1502] |
| `coach_imitation_surrogate` | 0.0799 | 0.1889 | 4.4330 | 0.1189 [0.1016, 0.1359] |

- `uniform_legal` Top-3 across 4 seeds: mean 0.0701 SD 0.0000 range [0.0701, 0.0701]
- `meta_prior` Top-3 across 4 seeds: mean 0.0938 SD 0.0000 range [0.0938, 0.0938]
- `recent_window_prior` Top-3 across 4 seeds: mean 0.2062 SD 0.0000 range [0.2062, 0.2062]
- `coach_imitation_surrogate` Top-3 across 4 seeds: mean 0.1889 SD 0.0000 range [0.1889, 0.1889]
- seed 42: `meta_prior` ΔTop-3 0.0210 [0.0036, 0.0388] → robust (CI lower > 0)
- seed 42: `recent_window_prior` ΔTop-3 0.1327 [0.1156, 0.1502] → robust (CI lower > 0)
- seed 42: `coach_imitation_surrogate` ΔTop-3 0.1189 [0.1016, 0.1359] → robust (CI lower > 0)
- seed 43: `meta_prior` ΔTop-3 0.0210 [0.0032, 0.0379] → robust (CI lower > 0)
- seed 43: `recent_window_prior` ΔTop-3 0.1327 [0.1157, 0.1497] → robust (CI lower > 0)
- seed 43: `coach_imitation_surrogate` ΔTop-3 0.1189 [0.1015, 0.1354] → robust (CI lower > 0)
- seed 44: `meta_prior` ΔTop-3 0.0210 [0.0043, 0.0380] → robust (CI lower > 0)
- seed 44: `recent_window_prior` ΔTop-3 0.1327 [0.1160, 0.1496] → robust (CI lower > 0)
- seed 44: `coach_imitation_surrogate` ΔTop-3 0.1189 [0.1018, 0.1356] → robust (CI lower > 0)
- seed 45: `meta_prior` ΔTop-3 0.0210 [0.0042, 0.0380] → robust (CI lower > 0)
- seed 45: `recent_window_prior` ΔTop-3 0.1327 [0.1161, 0.1500] → robust (CI lower > 0)
- seed 45: `coach_imitation_surrogate` ΔTop-3 0.1189 [0.1018, 0.1356] → robust (CI lower > 0)

- `meta_prior`: CI lower 0.0032, Holm threshold 0.0167 → fail
- `coach_imitation_surrogate`: CI lower 0.1015, Holm threshold 0.0250 → pass
- `recent_window_prior`: CI lower 0.1156, Holm threshold 0.0500 → pass

## P1 · T03 完整全局 BP 推演 / Full Rollout (4 seed)

运行数 / runs: 1;产物见 `reports\hokdraftbench_deep/`。

| algorithm | Top-1 | Top-3 | NLL | ΔTop-3 vs uniform | 95% CI |
|---|---:|---:|---:|---:|---|
| `uniform_legal` | 0.0094 | 0.0236 | 4.7512 | — |
| `meta_prior` | 0.0292 | 0.0944 | 4.6718 | 0.0683 [0.0589, 0.0778] |
| `recent_window_prior` | 0.0771 | 0.1875 | 3.9393 | 0.1584 [0.1430, 0.1739] |
| `coach_imitation_surrogate` | 0.0542 | 0.1139 | 4.5168 | 0.0879 [0.0736, 0.1028] |

| algorithm | full-match | prefix len | illegal acts | coverage | expert-legal |
|---|---:|---:|---:|---:|---:|
| `uniform_legal` | 0.0000 | 0.0000 | 0 | 0.8724 | 0.9385 |
| `meta_prior` | 0.0000 | 0.0764 | 0 | 0.8772 | 0.8361 |
| `recent_window_prior` | 0.0000 | 0.1597 | 0 | 0.8827 | 0.7601 |
| `coach_imitation_surrogate` | 0.0000 | 0.1667 | 0 | 0.8781 | 0.8094 |

- `uniform_legal` Top-3 across 4 seeds: mean 0.0236 SD 0.0000 range [0.0236, 0.0236]
- `meta_prior` Top-3 across 4 seeds: mean 0.0944 SD 0.0000 range [0.0944, 0.0944]
- `recent_window_prior` Top-3 across 4 seeds: mean 0.1875 SD 0.0000 range [0.1875, 0.1875]
- `coach_imitation_surrogate` Top-3 across 4 seeds: mean 0.1139 SD 0.0000 range [0.1139, 0.1139]
- seed 42: `meta_prior` ΔTop-3 0.0683 [0.0589, 0.0778] → robust (CI lower > 0)
- seed 42: `recent_window_prior` ΔTop-3 0.1584 [0.1430, 0.1739] → robust (CI lower > 0)
- seed 42: `coach_imitation_surrogate` ΔTop-3 0.0879 [0.0736, 0.1028] → robust (CI lower > 0)
- seed 43: `meta_prior` ΔTop-3 0.0683 [0.0589, 0.0776] → robust (CI lower > 0)
- seed 43: `recent_window_prior` ΔTop-3 0.1584 [0.1431, 0.1739] → robust (CI lower > 0)
- seed 43: `coach_imitation_surrogate` ΔTop-3 0.0879 [0.0740, 0.1028] → robust (CI lower > 0)
- seed 44: `meta_prior` ΔTop-3 0.0683 [0.0589, 0.0773] → robust (CI lower > 0)
- seed 44: `recent_window_prior` ΔTop-3 0.1584 [0.1420, 0.1744] → robust (CI lower > 0)
- seed 44: `coach_imitation_surrogate` ΔTop-3 0.0879 [0.0736, 0.1022] → robust (CI lower > 0)
- seed 45: `meta_prior` ΔTop-3 0.0683 [0.0589, 0.0777] → robust (CI lower > 0)
- seed 45: `recent_window_prior` ΔTop-3 0.1584 [0.1428, 0.1735] → robust (CI lower > 0)
- seed 45: `coach_imitation_surrogate` ΔTop-3 0.0879 [0.0739, 0.1030] → robust (CI lower > 0)

- `meta_prior`: CI lower 0.0589, Holm threshold 0.0167 → pass
- `coach_imitation_surrogate`: CI lower 0.0736, Holm threshold 0.0250 → pass
- `recent_window_prior`: CI lower 0.1420, Holm threshold 0.0500 → pass

## P2 · T04 跨版本 / Cross-Version (by year)

运行数 / runs: 3;产物见 `reports\hokdraftbench_deep/`。

| algorithm | Top-1 | Top-3 | NLL | ΔTop-3 vs uniform | 95% CI |
|---|---:|---:|---:|---:|---|
| `uniform_legal` | 0.0115 | 0.0139 | 4.7584 | — |
| `meta_prior` | 0.0679 | 0.1405 | 4.5901 | 0.1258 [0.1144, 0.1372] |
| `recent_window_prior` | 0.1091 | 0.2601 | 3.6069 | 0.2469 [0.2302, 0.2636] |
| `coach_imitation_surrogate` | 0.0682 | 0.1463 | 4.7502 | 0.1319 [0.1194, 0.1452] |

| condition detail | decisions | series | Top-3 best |
|---|---:|---:|---:|
| window 2024-01-01 .. 2025-01-01 | 2960 | 36 | 0.2601 |
| window 2025-01-01 .. 2026-01-01 | 23020 | 292 | 0.2468 |
| window 2026-01-01 .. 2026-11-01 | 22740 | 293 | 0.2795 |

## P2 · T05 跨联赛 LOTO / League-Out

运行数 / runs: 8;产物见 `reports\hokdraftbench_deep/`。

| algorithm | Top-1 | Top-3 | NLL | ΔTop-3 vs uniform | 95% CI |
|---|---:|---:|---:|---:|---|
| `uniform_legal` | 0.0058 | 0.0072 | 4.7581 | — |
| `meta_prior` | 0.0678 | 0.1393 | 4.5795 | 0.1305 [0.1230, 0.1382] |
| `recent_window_prior` | 0.0473 | 0.1045 | 4.3194 | 0.0956 [0.0767, 0.1149] |
| `coach_imitation_surrogate` | 0.0835 | 0.1831 | 4.0883 | 0.1750 [0.1672, 0.1831] |

| condition detail | decisions | series | Top-3 best |
|---|---:|---:|---:|
| held-out league 20250001 | 9760 | 120 | 0.1831 |
| held-out league 20260001 | 9700 | 120 | 0.2026 |
| held-out league 20250002 | 9440 | 120 | 0.2017 |
| held-out league 20260003 | 9280 | 120 | 0.1788 |
| held-out league 20240003 | 2960 | 36 | 0.2389 |
| held-out league 20260004 | 2880 | 37 | 0.2868 |
| held-out league 20250003 | 2840 | 36 | 0.2472 |
| held-out league 20260002 | 880 | 16 | 0.2841 |

跨折 worst-group / Cross-fold worst group:

| algorithm | mean Top-3 | worst fold Top-3 | gap |
|---|---:|---:|---|
| `uniform_legal` | 0.0279 | 0.0072 | 0.0208 (fail) |
| `meta_prior` | 0.1564 | 0.1393 | 0.0170 (fail) |
| `recent_window_prior` | 0.2070 | 0.1045 | 0.1025 (fail) |
| `coach_imitation_surrogate` | 0.1961 | 0.1742 | 0.0218 (fail) |

## P2 · T10 职业→大盘迁移 / Pro-to-Peak

运行数 / runs: 1;产物见 `reports\hokdraftbench_deep/`。

| algorithm | Top-1 | Top-3 | NLL | ΔTop-3 vs uniform | 95% CI |
|---|---:|---:|---:|---:|---|
| `uniform_legal` | 0.0020 | 0.0258 | 4.8151 | — |
| `meta_prior` | 0.0696 | 0.1516 | 4.6958 | 0.1259 [0.1232, 0.1284] |
| `recent_window_prior` | 0.0831 | 0.1848 | 4.3785 | 0.1590 [0.1567, 0.1613] |
| `coach_imitation_surrogate` | 0.0728 | 0.1592 | 4.9365 | 0.1335 [0.1308, 0.1361] |

## 边界 / Boundaries

- 全部数字均为行为保真度;没有独立胜负标签,不设胜率榜。
- T03 序列完全匹配率对全部基线为 0,是**负结果**:当前四个透明基线都无法自回归复现整局 20 手。
- T03 逐手顺序来自 `build_sequence` 模板重建(`order_source=reconstructed_from_sets`);
  真正逐手真值在外部 `bp_list`,发布状态 `TBD / 需确认`,不得把模板一致写成真实动作一致。
- T10 逐手顺序来自本地派生 peak parquet(`order_source=true_global_order`),源数据私有,聚合结果不对外发布。
- `coach_imitation_surrogate` 是透明替身,不是部署 selector;v29np 维持 `pending_reproduction`。
- 四个透明基线均为**确定性算法**(无随机采样);4 seed 的 seed 只影响 bootstrap 与任务采样(本轮 `--sample 0` 无采样),
  因此逐 seed 指标 SD=0 是预期结果,4 seed 只验证 bootstrap 稳定性而非模型随机性。

## 深度扩展 / Further depth

- [算法全谱系对照](HoKDraftBench_v0_spectrum.md):37 个已注册算法在同一决策集下的 imitation fidelity,
  含 surrogate / 机制测试标注。
- [泄漏与 as-of 消融](HoKDraftBench_v0_ablation.md):`global_rate` / `snapshot_lag0` / `snapshot_lag2` 四臂对照。
- [T03 复利误差分解](HoKDraftBench_v0_compounding.md):teacher-forced vs free-running 逐手 Top-1 差。
- [T03 学习类替身](HoKDraftBench_v0_learned_rollout.md):`masked_bc` / `listnet_hero_id` / `behavior_transformer`
  在 free-running rollout 下与透明基线的对照。
- golden hash 快照:`reports/hokdraftbench_v0/golden_hashes.json`;
  提交校验器:`scripts/validate_hokdraftbench_submission.py`(协议 §7.1,缺字段 → `pending_reproduction`)。
- [真顺序 forward 语料上的 T03](HoKDraftBench_v0_forward.md):44 局 BO7 / 8 系列赛,
  `order_source=true_bp_list_forward`,无重建伪影。
- [未来数据不变性审计](HoKDraftBench_v0_future_invariance.md):全 37 算法逐算法复核 as_of 纪律。
- [功效与 MDE](HoKDraftBench_v0_power.md):本 benchmark 在聚类口径下能分辨的最小效应。
- [受限层与开放问题仪器自检](HoKDraftBench_v0_restricted_open.md):T06 服务器模拟 + T07/T08/T09 非计分闸门。
- [T03 序列指标 CI 与 bootstrap 方法学](HoKDraftBench_v0_sequence_ci.md):序列级 95% CI;
  逐决策 bootstrap 宽度仅为聚类的 0.54×(低估不确定性,印证 §5.5)。
- [T10 peak 异常审计](HoKDraftBench_v0_peak_anomalies.md):发现并修复 1520 行多玩家视角重复上报;
  去重后 2 局重复 ban / 0 镜像 pick / 0 不完整序列,与 D6 跨源证据一致;
  T10 重跑 Top-3 变化 ≤0.0004,结论稳健。
- [窗口稳健性](HoKDraftBench_v0_window_robust.md):6 个月窗口 `recent_window_prior` 全部稳健且排序第一。
- [lag 连续谱](HoKDraftBench_v0_lag_spectrum.md):0/1/2/3/7 天单调轻微衰减,无陡峭模仿口径泄漏拐点。
- 版本链已注入每次 run 的 manifest(`code_commit` / `config_hash` / `data_version` / `contract_version`);
  提交校验器支持从 `version_chain` 映射字段。

协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。
