# 预注册：A1 分轮次禁用率 → ban selector 特征检验（结果前写定，2026-11-23）

> 本文在跑任何 A1 实验**之前**写定。开跑后不得改判据、阈值、seed、切分。
> 依据：`docs/NEW_DATA_AVAILABILITY.md`、`reports/round_ban_signal.md`。
> 这是六条关闭路线之后的首个新方向；必须吸取 combo 的教训
> （解释力 D PASS 但进 selector 后 Gate B FAIL），走完整 A1→A2→A3，不停在相关性。

---

## 0. 背景与动机（写定时已知，不作为结果）

- 分轮次禁用率（天元之翼 trends m5，firstRoundBanRate/secondRoundBanRate）在仓库里已有
  全 134 英雄 × 558 天数据，从未用于 selector。
- 时间分离 OOS 验证（440 ban 决策）：教练实际 ban 的首轮禁用率均值 22.45 vs 可用池 2.61，
  差 +19.84，配对 p=1.3e-35，聚类 CI [17.81,21.67]；agent 自己 top8 均值 12.20，低 10.25。
- **但**：解释力 ≠ 训练增益。本预注册只检验「作为 selector 候选特征能否提升与教练的一致率」，
  不宣称提升胜率、不宣称超越教练。

## 1. 数据与切分

- 复用 `scripts/marginal_gain_selector.py` 的 A/B 框架与数据切分：
  train 2026-08-01~09-01、val 2026-09-01~10-01、**test 2026-10-01~11-01**；
- rows cache `runs/selector_v27_rows.pt`；v27 数据加载、v32 rows 构建、v27 ranker 架构与 loss 全部固定不变；
- **特征构造**：从 `data/raw/tianyuan/2026-11-19/heroes/*/trends_m5.json` 建 date×hero 的
  `firstRoundBanRate` / `secondRoundBanRate` daily lookup；对每个候选英雄按**决策日期 as-of**
  取严格早于当日的最近值（避免用未来数据），缺失填 0 并带 available 标志；
- as-of 对齐与 `marginal_gain_selector.py::build_gain_lookup/add_gain` 完全一致，只换数据源与字段。

## 2. 假设与判据

**H1（核心，ban 决策）**：加入首轮/次轮禁用率特征后，ban selector 的 Top-3
与教练决策的一致率高于 control（不加该特征）。
- 主判据：配对 ΔTop-3 > 0 **且** series 聚类 bootstrap 95% CI 下界 > 0
  （B=5000，沿用 `series_level_ci.py::paired_cluster_delta`）；
- 4 seed（42/43/44/45）各自 ΔTop-3 同号为正记 `sign 4/4`；ensemble Top-3 为报告主值；
- NLL/Brier 方向单独报告，不并入 H1 判定。

**H2（守护）**：control 的 Top-3 应不低于现有部署基线水平（同 `marginal_gain_selector.py` 的
control 口径）；若 control 异常偏低（<0.15），先排查 rows/日期对齐，不得直接判定 H1。

**H3（pick 对照，可证伪的负面预期）**：同样特征加到 pick selector，ΔTop-3 预计 ≈0 或为负
（首轮禁用率主要解释 ban，不是 pick）。
- 若为显著正，记为意外发现但不并入 H1；需另开预注册确认，不得事后宣称 pick 也有效。

## 3. 统计口径（固定）

- 主指标：Top-3 一致率（与教练实际 ban/pick）；次级 Top-1、NLL、Brier、ECE；
- 配对差：按 series_id 聚类 bootstrap，B=5000，seed=20261123；
- 4 seed 训练（42/43/44/45），每 seed 报 Top-3，ensemble 报主值；
- 非法率 > 0 或归一化误差 > 1e-8 → 该臂 FAIL 并剔除（沿用 P1 kill criteria）。

## 4. Kill criteria（任一触发即关闭当前方向，不调参硬凑）

1. H1 的 ΔTop-3 ≤ 0 或 CI 跨 0 → **A1 FAIL，方向关闭**（不做 A2）；
2. H1 虽正但 4 seed 不同号（sign<4/4）→ 标记 `unstable`，需复验，不直接进 A2；
3. as-of 特征覆盖率 < 80% test 决策 → 数据问题，先修对齐，不判 FAIL 也不判 PASS；
4. 只在代理指标为正而 Top-3 为负 → 记为「代理增益未验证」，不宣称有效。

## 5. A2 / A3 前置声明（本次不做，先写清门槛）

- **A2**：仅当 A1 PASS 且 sign 4/4 才启动；把特征接入实际 ban selector 部署路径，做配对训练，
  判据沿用 Gate B（ΔNLL、ΔECE、ΔTop-3 + 98.75% 赛事聚类 CI）；FAIL 即关闭；
- **A3**：仅当 A2 PASS 才考虑部署；任何一步 FAIL 立即停止，不事后放宽阈值。

## 6. 表述边界（强制）

- 只允许「与教练 ban 决策的一致率 / 对齐专家决策」，禁止「提升胜率 / 超越教练 / 因果」；
- 2025 对局不用；只用 2026 test 窗口；
- 结果无论正负都归档到 `reports/round_ban_a1.{json,md}`，并更新 `docs/BP_RESEARCH_SYNTHESIS.md`；
- 若 FAIL，明确写入「解释力强但无训练增益」，与 combo 的 D PASS/Gate B FAIL 并列为教训。

## 7. 输出

```
reports/round_ban_a1.json / .md    # 逐假设 PASS/FAIL/无证据 + 配对 CI + 4 seed
scripts/evaluate_round_ban_selector.py   # A1 实验脚本（本次实现）
```
