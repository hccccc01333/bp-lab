# 实验 B/C 补充协议：覆盖 NO-GO 后的探索性搜索验证

> 2026-11-19。研究要求启动实验 B/C，**覆盖**
> [docs/value_credibility_protocol.md](value_credibility_protocol.md) 的 NO-GO 停止规则。
> 本协议记录覆盖事实并写死探索性口径，**不改变**实验 A 的结论，也不构成部署依据。

---

## 0. 覆盖声明与边界

1. 实验 A 的判定是 **NO-GO**：在固定 188 局 / 56 大场集合上未观察到可信的代理价值
   排序（[reports/value_credibility_a.md](../reports/value_credibility_a.md)）。
2. 用户于 2026-11-19 明确指令“启动 B/C”。本轮 B/C 因此是**用户覆盖闸门后的探索性验证**，
   目的仅为：
   - B：验证有限深度搜索机制在现有 selector 上能否跑通、是否稳定；
   - C：验证跨局资源搜索在现有系列赛环境上的可行性。
3. **禁止的表述**：不得写“胜率提升”“超过教练”“搜索有效”等结论。所有收益只能称
   **代理目标收益**或“与历史教练动作的一致性”，并必须同时报告在扰动下的稳定性。
4. **禁止的操作**：不改部署权重（当前仍是 `selector_v29_ens_ban.pt` +
   `selector_v29np_ens_pick.pt`，见 [docs/DEPLOYMENT.md](DEPLOYMENT.md)），不改任何
   serve 脚本，不把搜索结果接入 `draft_server.py`。
5. 若 B/C 的结果与 A 的 NO-GO 冲突，**以 A 为准**；B/C 只能提供机制层面的观察。

---

## 1. 实验 B：有限深度博弈搜索

### 1.1 输入与策略先验

- 从 2026-10 的真实比赛中采样决策点（优先有完整阵容与 as-of 特征的局）。
- 在每个决策点用**冻结的 v29 / v29np selector** 给出 Top-8 合法候选；这是策略先验，
  不重新训练、不微调。
- 候选集之外不允许搜索（受约束搜索），保证结果始终落在部署模型的合法输出附近。

### 1.2 对手模型（两个，必须都跑）

| 名称 | 定义 |
|---|---|
| `bc` | 对手下一手按 selector / 历史 pick 频率的 softmax 采样（行为克隆式） |
| `binding` | 在 `bc` 上叠加已验证的强绑定 pair 先验（如 王昭君+张良、艾琳+盾山，见 [docs/opponent_belief.md](opponent_belief.md)） |

### 1.3 代理评估器（搜索用一个、评判用另一个，禁止自评）

- `V_search`：透明规则分 = 版本强度 + 分路覆盖 + 强绑定 pair + 能力平衡 + 对位残差，
  权重固定并写在脚本里。
- `V_audit`：换一组权重或换一个分量集合的独立规则分，只用于评判叶子局面。
- **扰动对照**：对 `V_search` 的权重做 ±20% 随机扰动（20 次），记录首选动作变化率。

### 1.4 对比算法

1. `greedy`：按 selector 分数直接取 Top-1；
2. `beam`：深度 2–4、宽度 3，交替展开己方/对手手；
3. `puct`：受约束 PUCT，先验取 selector 概率，少量模拟（≤32 次/决策），叶子用 `V_search`。

### 1.5 预注册指标

- **合法性**：100%（任何非法动作直接判实验失败）。
- **教练一致性**：Top-1 / Top-3 命中历史教练动作（只作描述，不作结论）。
- **跨评分器一致性**：`V_audit` 下三种算法排序的相关性；不允许只用 `V_search` 自证。
- **稳定性**：对手模型切换与 `V_search` 扰动下首选动作保持不变的比例。
- **成本**：每决策的 selector 调用次数与运行时间。

---

## 2. 实验 C：跨局资源搜索

### 2.1 设定

- 从历史 BO5/BO7 系列赛重建逐局 10-pick 阵容与全局 BP 已用池。
- 对比：
  1. `greedy`：逐局独立贪心，不考虑后续英雄可用性；
  2. `series_aware`：按比分 / 局数 / 已用池，用按比分 DP 的系列赛价值
     （[reports/series_value_dp.md](../reports/series_value_dp.md)）评估整条系列赛的资源分配。
- 模拟器/OPE **不作为裁判**：既有结论是系列感知 A/B 平局且仪器盲区
  （[reports/series_counterfactual.md](../reports/series_counterfactual.md)）。

### 2.2 预注册指标

- **资源一致性**：搜索策略是否保留了更多高价值英雄到后期局（以固定的 meta 强度表计）。
- **与教练方案的偏离度**：每局阵容替换率、关键英雄保留/放弃的一致性。
- **代理收益**：`V_search` 在整条系列赛上的均值与按比分 DP 聚合值；必须同时报告不同
  奖励权重与两种对手风格下的结果。
- **稳定性**：更换代理评估器权重后的策略排名是否保持。

### 2.3 明确不宣称

- 不宣称真实系列赛胜率提升；
- 不宣称“系列感知优于教练”——[docs/series_and_lineup_value.md](series_and_lineup_value.md)
  已证明跨局特征在 selector 中无增量，[reports/series_counterfactual.md](../reports/series_counterfactual.md)
  已证明模拟器看不到该效果。

---

## 3. 产物与验收

```
reports/search_b_protocol_results.md / .json
reports/search_c_protocol_results.md / .json
```

验收标准只有一条：**报告里所有收益都带“代理”限定，且没有改部署**。
若不满足，本轮 B/C 视为无效实验。

### B 执行记录（2026-11-19）

32 个决策点、搜索深度 4 手、每决策 1 次 selector 调用。合法性 100%，
教练动作落在 Top-8 内 78.1%。教练 Top-1 命中：greedy 25.0% / beam 28.1% /
puct 18.8%；独立 V_AUDIT 叶子分：greedy 0.0563 > beam 0.0519 > puct 0.0509。
对手模型切换 stability 100%，但 V_SEARCH 权重扰动 stability 仅 27.2%。
**机制能跑通，但搜索没有产生可测的代理收益提升，且对代理价值权重高度不稳定。**
详见 [reports/search_b_protocol_results.md](../reports/search_b_protocol_results.md)。

> 已知限制：决策点由 `games.parquet` 的逐方集合按 KPL 模板重构 20 手，
> 同队连选块内的真实顺序在归档里不可辨识（见
> [docs/bp_series_framework.md](bp_series_framework.md) §1.3）。这影响状态真实性，
> 但不影响“搜索机制与稳定性”这一层结论。

### C 执行记录（2026-11-19）

30 个 BO5/BO7 大场 × 6 条件（2 对手风格 × 3 资源权重），赛果用
`ConstantSimulator(blue_edge=0)` 采样，**不作为结果指标**。aware − greedy
代理分 **+0.0085**，大场级 bootstrap 95% CI **[−0.0017, +0.0188] 跨 0**；
代理系列赛价值 0.5105 → 0.5124；后期局高价值英雄数差 −0.0078；
V_SEARCH 权重扰动 stability 81.0%。分条件看，资源权重 w_res=1.0 时
代理分反转为负（−0.0042 / +0.0043）。
**结论：系列感知资源搜索没有稳健的代理收益，且对资源权重符号敏感。**
详见 [reports/search_c_protocol_results.md](../reports/search_c_protocol_results.md)。

## 4. 复现

脚本实现后补命令行。运行环境：Windows，CPU，单线程 torch。
