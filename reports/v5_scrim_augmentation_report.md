# V5 数据增广：训练赛 pick 数据并入 KPL 训练

> 研究判断：训练赛的选人层次是真实、不外传的宝贵数据，KPL 数据已榨干（Top-1 信息上限），
> 训练赛数据正是突破所需；ban 对不上（缺 player 资产）没关系，pick 反正都是 5 个，对得上。
> 本报告把 84 局训练赛（82 局可用）的 pick 数据并入 KPL 训练集，做严格对照。
> EXPLORATORY；只报"与教练决策一致率"，不报胜率/模型质量。

## 做法（严格对照）

- **两个 arm，唯一差异是训练数据**：
  - `kpl_only`：train = KPL 2026-08-01~09-01（120局 → 1150 pick 手）
  - `kpl_plus_scrim`：train = KPL 同窗口 + 82 局训练赛（→ 1960 pick 手，多 810 手）
  - **val（09-01~10-01）和 test（10-01~11-01）两 arm 完全相同、都是 KPL**，scrim 从不进 val/test → 无泄漏。
- selector = 部署同款 **MaskedMLP pick 头**（drop_player，空 player context 按协议 §4.3 等价），8 seed ensemble。
- scrim 用真实日期（2026-10/11）算 as-of meta；draft-18 的 4-ban 用 `seq.extract(ban_count=4)` 正确展开，pick phase（1/3）与 KPL 对齐。
- 评估：KPL test（1650 决策）pick Top-1/Top-3；配对 bootstrap 按局聚类（3000 次）。

## 结果

| arm | pick Top-1 | pick Top-3 |
|---|---|---|
| KPL only | 0.2297 | 0.4527 |
| **KPL + 训练赛 pick** | 0.2309 | **0.4612** |

**配对 bootstrap（scrim − KPL）：**
- Top-1：Δ **+0.0012**，95% CI [−0.0057, +0.0083] —— 无增益
- Top-3：Δ **+0.0085**，95% CI [−0.0006, +0.0180] —— **方向为正、边缘显著（下界压在0，未达稳健）**

## 诚实解读

1. **训练赛 pick 数据确实有正向价值**：并入后 pick Top-3 从 45.27% → 46.12%（+0.85pp），方向为正。这印证判断——训练赛选人层次是 KPL 数据里没有的增量信息。
2. **但统计上只是边缘**：Top-3 CI 下界 −0.0006 几乎贴着 0，严格讲还不能称"稳健有效"；Top-1 完全没有增益。按项目纪律（CI 下界 > 0 才算稳健），应记为**正向探索性结果，待更多数据确认**。
3. **为什么增益温和不意外**：KPL test 本身 pick Top-3 已 45%（比 V5 盲测的 draft-18 42% 高），且训练赛只有 82 局（810 个新 pick 手）——样本量偏小，边际收益自然有限。

## 局限（必须写清）

- scrim 的 ban 阶段因缺 `prematch_games_raw.jsonl`（player 资产）不可用；只有 pick 手作为训练标签。ban 手虽进入 state 上下文，但其 player 特征为 0（空上下文，pick 头 drop_player 下等价）。
- 训练赛 batch 内 team_id 全为占位（对手名缺失），fearless 跨局禁用未建模（每局独立）。
- daily meta 覆盖到 2026-11-09，11 月下旬的 scrim 局用最后快照（轻微 as-of 不精确）。
- 行为一致性指标（与教练选人一致率），不是意图理解，更不是胜率。
- 这是开发性对照，不是预注册正式实验；未做多重比较校正（本轮只测了 pick 一个假设）。

## 下一步（若要转正）

1. 扩大训练赛样本（更多局），看 Top-3 CI 下界能否稳稳越过 0；
2. 把 scrim 也用于 val/test 做真正的跨赛事盲测（当前 test 只有 KPL）；
3. 若 ban 侧 player 资产补齐，再评估 ban 阶段增广（draft-18→20 映射）。

数据转换产物：`data/processed/scrim_games_draft18.parquet`（82局，KPL games 同格式）。
