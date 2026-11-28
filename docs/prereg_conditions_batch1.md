# 预注册：条件消融批次 1 — S4 窗口长度 / S2 全局 BP（结果前写定）

> 对应 `docs/bp_research_program.md` §4 的条件矩阵。先把两个**便宜且可解释**的轴跑掉，
> 用于回答"近期窗口优势的来源是什么"和"全局 BP 规则是否改变结论"。

---

## 1. 固定设置

- split = test（2026-10），sample = 300，seed = 42，n-boot = 1000；
- 算法固定为 4 个 P0 快速基线：`uniform_legal`, `meta_prior`, `meta_prior_lagged_91m`, `recent_window_prior`；
- 输出目录 `reports/bench_conditions/`；不覆盖已有结果。

## 2. S4：近期窗口长度

水平：`--recent-window-days` ∈ {14, 30, 60, 120, 240}（60 为 P0 默认值）。

**假设 H-S4**：`recent_window_prior` 的 NLL 随窗口长度呈 U 形（过短噪声大、过长受旧版本拖累），
60–120 天附近最优。
**判据**：各水平 NLL 的 95% 聚类 bootstrap CI；若相邻水平 CI 重叠，只报"无分辨率"，
不宣称最优点。次要报告 ΔNLL(vs meta_prior) 在各水平的符号。

## 3. S2：全局 BP 开关

水平：`global_bp=True`（默认）vs `--no-global-bp`。

**假设 H-S2**：关掉全局 BP 后，动作掩码更宽、候选集更大，所有算法 Top-3 下降；
但 `recent_window_prior` 相对 `meta_prior` 的优势（ΔTop-3、ΔNLL）在两个水平下方向一致。
**判据**：两个水平下的配对差 CI；若优势在某水平消失或反号，记为"条件依赖"，
不得宣称普适性。

## 4. 边界与停止

- 300 决策、单 seed、41 系列赛、单一联赛 —— 只作方向性诊断；
- `info_mode` 对 P0 算法无输入影响（它们不读观测），故 S3 本批不跑，待接入读状态算法后再做；
- BO3 在部署时窗无样本，S1 本批不跑；
- 任何非法动作 > 0 → 立即停止并修 harness。

## 5. 输出

`reports/bench_conditions/<timestamp>/*.json|csv`，汇总写入
`reports/bench_conditions/CONCLUSION.md`，逐轴判定 PASS / 无分辨率 / 条件依赖。
