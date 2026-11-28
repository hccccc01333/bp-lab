# 预注册：P0 基线横评（2026-11-20，结果前写定）

> 对应 `docs/bp_research_program.md` §3–§4 与 `docs/survey_2021_2026/README.md` §2 的 P0 阶段。
> 本文件在第一次完整 test-set 横评开跑前写入；开跑后不得改判据、阈值或主指标。

---

## 1. 问题

在统一 harness（`src/kplbp/bench/`）上，对同一批 BP 决策比较 7 个 P0 基线：

```
uniform_legal, meta_prior, meta_prior_lagged_91m, recent_window_prior,
coach_imitation_surrogate, ilp_lineup, series_dp_marginal
```

要回答的不是"哪个模型最强"，而是三件事：

1. **尺子是否可信**：合法率是否为 0、随机基线是否最差、指标是否能复现已知结论；
2. **近期窗口优势是否泛化**：此前在完整 selector 上验证的"近期窗口 > 全历史"是否也出现在
   纯频率/先验类方法上（若是，则它是数据层面的性质，不是 selector 架构的产物）；
3. **代理价值类方法是否有信号**：系列赛 DP 边际与 ILP 是否比纯频率更接近教练动作。

---

## 2. 数据切分（不可改）

| 切分 | 范围 | 用途 |
|---|---|---|
| test | 2026-10-01 ~ 2026-10-27（`games.parquet` 165 局） | 主比较 |
| forward | 2026-11（归档外，约 620 决策） | 纯 OOS 复验；若文件不可用则记 N/A，不填估计值 |
| val | 2026-09（39 局） | 仅守护，不用于超参 |

切分窗口、as-of 滞后（91m 快照 ≥2 天）写在 harness manifest 里，见
`reports/bench/bench_*.json` 的 `manifest.split_windows` / `manifest.as_of_policy`。

---

## 3. 假设与判据（预先锁定）

**H1（主假设）**：`recent_window_prior` 的候选集 NLL 低于 `meta_prior`。
- 判据：ΔNLL = NLL(recent) − NLL(meta) < 0，且按系列赛聚类 bootstrap 95% CI 上界 < 0。
- 若成立：近期窗口优势泛化到频率类方法；若不成立：该优势是 selector 特有的，需另找机制。

**H2（次假设）**：`coach_imitation_surrogate` 的 Top-3 高于 `meta_prior`。
- 判据：ΔTop-3 > 0 且 95% CI 下界 > 0。
- 注意：这是**代理模仿模型**，不是部署的 v29np；不能据此推断部署模型表现。

**H3（尺子守护）**：`uniform_legal` 在 Top-1/Top-3/NLL 上均为最差或并列最差；
所有算法的非法动作数 = 0。任一违反 → 本轮结果作废，先修 harness。

**H4（预期负结果）**：`series_dp_marginal` 与 `ilp_lineup` 在 Top-3 / NLL 上不优于
`recent_window_prior`。
- 若反而优：不是"价值模型可信了"的证据，须先排除价值代理与频率先验共用了同一 meta 信息
  （`proxy_game_win` 用了 meta pick rate），并做剥离 meta 后的复验。

---

## 4. 指标与统计

- 主指标：候选集 NLL；次级：Top-1 / Top-3 / Top-5、Brier、ECE、熵、延迟；
- 全部按 `phase`（ban/pick）、`game_index`、`bo`、`side`、`hand_index` 分层报告；
- 配对差用**按系列赛聚类 bootstrap**（series id 缺失时退到 league 簇），B=5000，seed=20261120；
- 随机性算法用 4 seed（42/43/44/45）报告 mean±sd 与符号一致性；确定性算法单跑；
- 比例另报 Wilson 95% CI。

---

## 5. 停止/失败判据

- H3 失败 → 立即停止，修 harness 后重跑；
- 任一算法的非法动作 > 0 → 该算法判 FAIL 并从横评剔除；
- test 与 forward 结论符号相反 → 标为"不稳定"，不得宣称方向性结论；
- 只在代理指标（如 DP 系列胜率）为正、主指标为负 → 记为"代理增益，未验证"。

---

## 6. 输出

```
reports/bench_p0/<timestamp>/manifest.json      # 协议版本/切分/seed/算法清单
reports/bench_p0/<timestamp>/summary.csv        # 全指标 + 分层
reports/bench_p0/<timestamp>/paired.json        # H1/H2/H4 的配对差与 CI
reports/bench_p0/CONCLUSION.md                  # 逐假设判定：PASS / FAIL / 无证据
```

 `CONCLUSION.md` 必须逐条写清：是**条件不成立**、**方法错误**，还是**信息缺失**；
不得用"模型容量不够"这类不可证伪的说法收口。
