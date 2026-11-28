# 天元之弈反事实价值标签（数据管线说明）

> 2026-11-20。本文只描述**数据构建**，不宣称任何训练收益。
> 训练实验若要做，须另写预注册协议（参照 `docs/agent_l2_soft_labels.md` 的纪律）。

## 1. 动机与目标

用户的新数据源：`https://tianyuanzhiyi.com/battle`，阵容胜率分析器，查询近期真实对局数据。

目标：对每局 KPL 对局，估计「如果把某个位置的英雄换成另一个同位置英雄，这套阵容在大盘数据里会更强还是更弱」，输出连续标签 `delta_value`，供 BP agent 作为辅助价值 / reward 目标。

## 2. 站点 API 实测能力（2026-11-20）

| 接口 | 用途 | 实测限制 |
|---|---|---|
| `GET /api/allheroes` | 英雄字典（134 个，id 与本项目一致） | 无 |
| `GET /api/match/find` | 组合胜率 + 对局 ID | 5 秒/次；`days` 仅支持 ≤30；单阵营 1-3 英雄有样本（1v1 数千场、3 英雄约 200 场），4-5 英雄返回 0 场 |
| `GET /api/match/detail` | 单局完整阵容 / KDA | 0.5 秒/次 |
| `GET /api/hero/lane-matchups` | 每英雄每分路的**分路对位**（counter）与**分路组合**（synergy）胜率表 | 服务端缓存；每英雄 × 5 分路共 670 次请求即可覆盖全英雄 |

**关键结论**：无法直接检索完整 10 人阵容的同款对局（4-5 英雄组合样本为 0），
所以采用「KPL 对局上下文 + 站点成对胜率」的组合方式构造反事实标签。

## 3. 管线

```
scripts/scrape_tyzy_stats.py
    src/kplbp/data/tyzy.py  (带磁盘缓存 / 限流 / UTF-8)
    -> data/processed/tyzy_pair_stats.parquet   (40,206 行成对胜率)
    -> data/processed/tyzy_heroes.parquet

scripts/build_counterfactual.py
    -> data/processed/counterfactual_labels.parquet
    -> reports/counterfactual_report.md

scripts/analyze_counters.py
    -> data/processed/tyzy_counter_pairs.parquet   (25,158 对)
    -> reports/counter_synergy_report.md
```

### 标签定义

- 分路分配：KPL 英雄角色表 + 站点分路先验，匈牙利算法一一分配（5 英雄 → 5 路）。
- 上下文价值：`value(h | own, enemy) = 0.5 × 同队协同胜率均值 + 0.5 × 对位胜率均值`，
  按样本量加权（单个对上限 3000）。
- 反事实标签：`delta_value = value(候选英雄) − value(原英雄)`，
  只保留 2025-2026 出场 ≥10 次、且成对样本合计 ≥100 的候选。

## 4. 产出规模

- 标签 **601,813 行**，覆盖 **3,036 局** KPL 对局（2025-2026）。
- `delta_value` 均值 −0.004，标准差 0.030（原 KPL 选择平均略优于候选，符合直觉）。
- 中路原选择优势最明显（候选平均 −0.012）；打野候选略优（+0.003）。
- 与 KPL 胜负的相关系数约 −0.015（接近 0）——这是预期内的：
  标签衡量「相对候选的 draught 质量」，不是「这局会不会赢」。

## 5. 使用方式

```python
from kplbp.data.counterfactual import load_labels, CounterfactualValue, auxiliary_reward

labels = load_labels()                  # 反事实标签表
model = CounterfactualValue.load()      # 成对胜率查询模型
r = auxiliary_reward(model, blue_picks, red_picks, scale=1.0)
```

```bash
python scripts/inspect_counterfactual.py --game <battle_id> --top 5
python scripts/inspect_counterfactual.py --best-swaps 12
```

## 6. 数据边界与风险

- 大盘是**巅峰赛公开数据**，与 KPL 职业赛的队伍协同、版本节奏不同；
  只能作为统计代理，不能当因果结论。
- 站点胜率已内含英雄自身强度；`delta` 同时包含「英雄强度」与「阵容适配」，
  当前未拆分成两项。
- 候选池按 KPL 2025-2026 出场频次筛，站点新英雄 / 冷门英雄覆盖不足。
- `days` 固定 30，数据会随版本漂移；重跑 `scrape_tyzy_stats.py --no-cache` 可刷新
  （注意缓存目录 `data/raw/tyzy_cache`）。

## 7. 尚未做

- 未接入 PPO / BC 训练（需先写预注册协议）。
- 未做「完整 10 人阵容」匹配（API 不支持，见 §2）。
- `scripts/fetch_lineup_winrate.py` 是另一条私有营地数据路线（需登录态），
  与本文公共数据路线互补，不要混用口径。
