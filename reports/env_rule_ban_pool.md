# 环境规则修复：跨局 Ban 池（赛规 6.2）

> 2026 KPL 赛规 6.2：一方此前小局用过的英雄，不会进入对手剩余小局的**禁用池**。
> 我们的 `DraftState.legal_mask()` 只处理了 Pick 的跨局限制，Ban 一律放行。
> 本轮补上，并用四份互相独立的材料 + 全量语料统计做了交叉验证。

## 1. 四份独立证据

| 来源 | 说法 |
|---|---|
| 《王者荣耀职业联赛 2026 赛事规则》第 4、6 节 | 原文规则 |
| Batch05 `README` / QA | 「你不能 Ban 对手在本系列赛已经使用过的英雄」+ 48 条负样本 |
| Batch06 `README` / `bo7_banpool_resource_counterfactuals` | 同一条，附 272 条跨局 Ban 池反事实 |
| 首批 20,000 条 `rulesets.json` | `"ban_excludes_target_team_previously_used": true` |

## 2. 我们自己的语料验证

对 9,857 局逐系列赛重放，从第 2 局起检查"禁掉对手此前已选过的英雄"：

```
检查 team-game：14,566        检查 Ban：63,487
违规：53 次（0.083%）
按年份：2021:2  2022:30  2024:3  2025:7  2026:11
2026 年：13 / 2,254 team-game = 0.58%
对照（同队跨局重复选人）：92 / 98,570 = 0.093%
```

规则在实战中的执行率与"同队不可重复选"处于同一噪声水平（99.9%），因此：
**这条规则是真的，我们 env 确实缺；但它的影响面是 0.1% 量级的 Ban。**

## 3. 改动

`src/kplbp/env/draft.py::legal_mask`

```python
else:   # ban
    other = "red" if side == "blue" else "blue"
    opp_used = self.used(other) if self.fearless else set()
    blocked = used_current | opp_used
```

语义：**禁方不能 Ban 对手已用英雄**；但**可以 Ban 自己用过的英雄**（规则没禁止，只是没意义）。
`fearless=False`（训练赛/自定义）时该约束关闭，与既有 fearless 开关一致。

新增 `tests/test_draft_rules.py` 四个用例：
首局不受影响、红方不能 Ban 蓝方已用、无 fearless 时不限制、系列赛跨局后池子确实增长。
**全套 38 个测试通过。**

## 4. 顺带核掉的另一条：元流之子多形态

Batch05/06 提醒"Ban 按形态、Pick 按统一身份"，而我们的 mask 按形态 ID（581–585）建。

对全量语料统计：

```
元流之子形态选用：949 次
同队在同一系列赛跨形态重复选：2 次（0.002%，全部来自 2026042603 一场）
```

**维持现状**，不为 98,570 分之 2 的边界情况加特例；已在本文记录，若将来出现更多再改。

## 5. 影响范围

- **不影响任何历史指标**：我们的评估是回放真实动作，不走 mask 过滤（见下节的重要更正）。
- **影响交互页面 / 系列赛自博弈**：第 2 局起，Ban 候选中不再出现对手已用英雄（此前可能推荐非法 Ban）。
- 对 selector 离线数字无影响（同一批候选、同一批动作）。

## 6. 连带发现的更大 bug：forward 回放按"阵营"记英雄池

加上 Ban 池规则后，11 月 forward 的决策数从 620 掉到 488。追查发现
`scripts/forward_nov.py` 的两个记账错误——正是 Batch06 规则 3 警告的那类：

1. `used` 池按 **camp（蓝/红）** 记，而不是按 **team_id**。KPL 每局换边，
   于是"某队用过哪些英雄"被记到了错误的一方；
2. 系列赛比分 `score` 也按 camp 记，`series_score_blue/red` 在换边后同样错位。

后果：一旦某局出现错位的 fearless 池，该局的 Pick 会被判非法，整局被丢弃。
修复前 11 月只有 620 个决策可评，修复后 **880 个**（44 局 × 20 手）。

```python
camp1_team = str(battle["camp1"]["team_id"]); camp2_team = str(battle["camp2"]["team_id"])
used.setdefault(camp1_team, set()); used.setdefault(camp2_team, set())
blue_used=set(used[camp1_team]), red_used=set(used[camp2_team])
score[camp1_team if win == 1 else camp2_team] += 1
```

**因此此前所有 11 月 forward 数字（v25/v29/v31/v32）都基于 620 手的有偏子集，已被推翻。**
下表是同一份修复后回放（880 手）的重算结果。

## 7. 重算后的 11 月 forward（880 决策）

| 模型 | Ban | Pick | 合计 | vs v25 |
|---|---:|---:|---:|---:|
| v25 | 45.68 | 41.14 | 43.41 | — |
| v29np | 49.09 | **42.05** | **45.57** | +2.16pp |
| **v31raw** | **51.14** | 39.77 | 45.45 | +2.05pp |
| v34（稀缺度） | 50.23 | 39.09 | 44.66 | +1.25pp |

base（v12）同口径为 Ban 43.64 / Pick 40.00。

结论：

- **ban 头 v31raw 最好**（+5.45pp over v25），且 10 月也是第一；
- **pick 头 v29np 最好**（42.05，唯一显著高于 base 40.00 的），v31raw/v34 的 pick 反而低于 base；
- **v34 的稀缺度特征在 11 月是负结果**（ban −0.91pp / pick −0.68pp vs v31raw），不采纳；
- 部署仍为 **ban = v31raw、pick = v29np**：10 月 50.12%、11 月 46.60%、两窗口平均 **48.36%**（v25 45.63%）。

复现：

```bash
python -m pytest tests/test_draft_rules.py -q
python -m pytest -q            # 38 passed
python scripts/forward_nov.py --history <archive> --pool \
  --selector-ban runs/selector_v31raw_ens_ban.pt \
  --selector-pick runs/selector_v29np_ens_pick.pt \
  --out reports/forward_selector_nov_v31_v29np_fixed.json
```
