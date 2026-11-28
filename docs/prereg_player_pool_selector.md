# 预注册：KPL 选手英雄池 → selector 特征检验（结果前写定，2026-11-23）

> 本文在跑任何实验**之前**写定。开跑后不得改判据、阈值、seed、切分。
> 依据：选手登场数据分析（登场 8x+ 英雄胜率 55% vs 1x 36%；选手池中位数 13 英雄）。
> 教训：A1（分轮次禁用率）描述性极强 p=1.3e-35 但训练增益 CI 跨零 → FAIL。
> 本实验是全新数据维度（选手层），但仍须走完 A/B 配对检验，不停在相关性。

---

## 0. 背景与动机（写定时已知，不作为结果）

- 本项目 games.parquet 无选手字段；但外部 KPL 历史数据（另一项目目录）的
  `battle_player_list` 与 `players.csv` 含真实选手-英雄登场记录（2026 赛季 124 选手、18 队）。
- 数据验证：反复登场的英雄胜率显著更高（8x+ 55.1% vs 1x 36.0%），说明"登场次数"
  是"真会玩"的有效代理；选手池中位数 13 英雄、高度集中（top-3 占 52%）。
- 假设：教练 ban/pick 时会考虑选手英雄池（ban 对方绝活、pick 自己招牌）。
  selector 若知道候选英雄是否属于当前决策方队伍的选手池，可能提升与教练决策的一致率。
- **禁止**宣称提升胜率/超越教练；只测一致率（模仿轨道）。

## 1. 数据与连接链（已验证）

- 每个决策 di：`series_ids`(match_id) + `game_nos` + `sides`；
- **已验证映射**：side0=camp1(blue)、side1=camp2(red)，expert 英雄与 bp_list 精确对齐（6/6）；
- 通过 KPL match/battle 文件取 camp→team_id，再连 players.csv（队伍 id 格式一致）；
- 41/41 test series 全部映射到真实 team_id；
- **as-of 规则**：对决策日期 d，只用 d 之前（严格早于 d）的选手登场记录统计该队选手池，
  避免用未来信息（players.csv 覆盖到 2026-10-16，test 到 11-01，后段靠 as-of 历史）。
- selector 切分固定：train 2026-08-01~09-01、val 09-01~10-01、test 10-01~11-01；
  v27 rows cache、架构、loss、4 seed（42/43/44/45）、v32 build_rows 全部不变。

## 2. 特征设计（固定）

对每个候选英雄 c，追加 2 维：
- `own_pool_strength(c)` = 当前决策方队伍中，as-of 玩过 c 的选手的最多登场次数（无则 0）；
- `opp_pool_strength(c)` = 对方队伍中，as-of 玩过 c 的选手的最多登场次数（无则 0）。

理由：own 高=自己人有把握（倾向 pick）；opp 高=对方绝活（倾向 ban）。
用"队伍内任一选手的最多登场次数"而非"玩过的人数"，因为登场次数是熟练度代理（见背景）。
ban 与 pick 两臂共用同一特征（不按 phase 分叉，避免事后调参）。

## 3. 假设与判据

**H1（核心，ban 决策）**：加入选手池特征后，ban selector 的 Top-3 一致率高于 control。
- 主判据：配对 ΔTop-3 > 0 **且** series 聚类 bootstrap 95% CI 下界 > 0
  （B=5000，seed=20261123，`series_level_ci.py::paired_cluster_delta`）；
- 4 seed 各自 ΔTop-3 同号为正记 sign 4/4；ensemble Top-3 为报告主值；
- NLL/Brier 方向单独报告，不并入判定。

**H2（pick 决策）**：同特征在 pick arm 的 ΔTop-3（预期信号弱于 ban，但方向未知）。
- 单独报告，不与 H1 合并；pick 若显著正是意外发现，需另开预注册确认，不得事后宣称。

**H3（守护）**：control ban Top-3 应 ≥0.15（正常量级）；否则先排查连接链，不判 H1。

## 4. 统计口径（固定）

- 主指标 Top-3 一致率；次级 Top-1、NLL、Brier、ECE；
- 配对差按 series_id 聚类 bootstrap，B=5000，seed=20261123；
- 4 seed 训练（42/43/44/45），ensemble 报主值；
- 特征覆盖率 < 70% test 决策 → 数据问题，先查连接，不判 FAIL 也不判 PASS。

## 5. Kill criteria（任一触发即关闭，不调参硬凑）

1. H1 的 ΔTop-3 ≤ 0 或 CI 跨 0 → **A1 FAIL，方向关闭**（不做后续部署）；
2. H1 正但 sign<4/4 → 标记 unstable，不进部署；
3. 覆盖率 <70% → 先修连接，不判定；
4. 只在代理指标为正而 Top-3 为负 → 记「代理增益未验证」，不宣称有效。

## 6. 表述边界（强制）

- 只允许「与教练 ban/pick 决策的一致率」，禁止「提升胜率/超越教练/因果」；
- 不用 2025 对局；只用 2026 test 窗口；
- 结果无论正负归档 `reports/player_pool_a1.{json,md}` 并更新 `docs/BP_RESEARCH_SYNTHESIS.md`；
- 若 FAIL，明确写「选手池信息强 related 但无训练增益」或「无增益」，与 A1 分轮次禁用率并列。

## 7. 输出

```
scripts/evaluate_player_pool_selector.py     # 实验脚本
reports/player_pool_a1.json / .md            # 逐假设 PASS/FAIL + 配对 CI + 4 seed
```
