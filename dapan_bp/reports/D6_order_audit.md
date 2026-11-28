# D6 BP 顺序模板还原与审计

## 0. 数据
- `player_bp_peak.parquet` 62,780 行 / 2,978 个 game_key / 3,139 个完整 BP 实例（部分 game_key 被多个 logger 重复抓包，故实例数>game_key 数）。
- `peak_bp_fresh.parquet` 93,760 行 / 4,688 局 / 2026-10-18→2026-11-19。

## 1. (Q7) global_order → (phase, team, kind, order) 映射
| go | phase | team | kind | order | 一致? | 行数 |
|---|---|---|---|---|---|---|
| 0 | ban1 | blue | ban | 0 | ✅ | 3139 |
| 1 | ban1 | red | ban | 0 | ✅ | 3139 |
| 2 | ban1 | blue | ban | 1 | ✅ | 3139 |
| 3 | ban1 | red | ban | 1 | ✅ | 3139 |
| 4 | ban1 | blue | ban | 2 | ✅ | 3139 |
| 5 | ban1 | red | ban | 2 | ✅ | 3139 |
| 6 | pick1 | blue | pick | 0 | ✅ | 3139 |
| 7 | pick1 | red | pick | 0 | ✅ | 3139 |
| 8 | pick1 | red | pick | 1 | ✅ | 3139 |
| 9 | pick1 | blue | pick | 1 | ✅ | 3139 |
| 10 | pick1 | blue | pick | 2 | ✅ | 3139 |
| 11 | pick1 | red | pick | 2 | ✅ | 3139 |
| 12 | ban2 | red | ban | 3 | ✅ | 3139 |
| 13 | ban2 | blue | ban | 3 | ✅ | 3139 |
| 14 | ban2 | red | ban | 4 | ✅ | 3139 |
| 15 | ban2 | blue | ban | 4 | ✅ | 3139 |
| 16 | pick2 | red | pick | 3 | ✅ | 3139 |
| 17 | pick2 | blue | pick | 3 | ✅ | 3139 |
| 18 | pick2 | blue | pick | 4 | ✅ | 3139 |
| 19 | pick2 | red | pick | 4 | ✅ | 3139 |
- **结论：20 个槽位全部在 100% 的 3,139 个实例中唯一确定**（是）。BP 顺序是硬编码模板，不是玩家自选。

### 分段结构与假设比对
| 阶段 | global_order | 阵营序列 | 每队手数 | 结构 |
|---|---|---|---|---|
| ban1 | 0–5 | 蓝红蓝红蓝红 | 蓝3/红3 | 交替 |
| pick1 | 6–11 | 蓝红红蓝蓝红 | 蓝3/红3 | 1-2-2-1 |
| ban2 | 12–15 | 红蓝红蓝 | 蓝2/红2 | 交替 |
| pick2 | 16–19 | 红蓝蓝红 | 蓝2/红2 | 1-2-1 |
- **与假设模板逐条比对**：
  - 先 3 ban（蓝1红1蓝2红2…）：✅ ban1 蓝3/红3，蓝先手，严格交替。
  - pick 1-2-2-1：✅ pick1 阵营序列 蓝红红蓝蓝红 = 蓝1→红2→蓝2→红1。
  - 再 2 ban：✅ ban2 蓝2/红2，但**红先手**（红蓝红蓝）——假设未指明先手，这是补充细节。
  - pick 1-2-1：✅ pick2 阵营序列 红蓝蓝红 = 红1→蓝2→红1，**红先手**。
  - order 字段是每队跨阶段累计序号：ban1/pick1 用 0,1,2；ban2/pick2 用 3,4。

### fresh 4,688 局的行顺序交叉验证（无 global_order，用行序）
- kind 序列唯一值 1：{'BBBBBBPPPPPPBBBBPPPP': 4688}
- team 序列唯一值 1：{'brbrbrbrrbbrrbrbrbbr': 4688}
- 期望 kind=BBBBBBPPPPPPBBBBPPPP, team=brbrbrbrrbbrrbrbrbbr → 匹配率 kind=100.0%, team=100.0%

## 2. (Q8) team_ban_cnt=3 与 global_order 0–19 的一致性审计
- `team_ban_cnt` 全表唯一值：[3]；`team_pick_cnt` 全表 NaN（字段不可用）。
- global_order 中 kind='ban' 的槽位数：**10**（ban1 6 + ban2 4）；每队 5 个 ban 槽。
- 每 game_key × team 的 ban 行数：min=5, max=15, 中位=5；蓝/红各 5 的比例=95.0%（按实例 20 行/局计）。
- pick 行数：蓝中位=5，红中位=5。
- 完整性：同一(game_key,hero_id) 同时出现 ban 和 pick 的比例=0.00%（应为 0）。
- **判读**：`team_ban_cnt=3` **只等于首轮 ban1 的每队 3 个 ban**，不是每队总 ban 数；每队总 ban = 3(ban1) + 2(ban2) = **5**。若下游直接用 team_ban_cnt 当总 ban 数，会少算 2 个/队（少算 40%）。这是字段语义陷阱，须在状态机里显式建模两阶段。

## 3. (Q9) 顺序模式差异：pvpType / battleType 能否区分巅峰 vs 排位？
- pvpType: 唯一值=[5] (nunique=1)
- battleType: 唯一值=[32] (nunique=1)
- mapName: 唯一值=['巅峰赛'] (nunique=1)
- mapName: 唯一值=['巅峰赛'] (nunique=1)
- bp_complete: 唯一值=[True] (nunique=1)
- battle_index: 唯一值 [1, 2, 3, 4]；每 game_key 的 battle_index nunique 分布={1: 2894, 2: 83, 3: 1}。
- 只读对照 `games.parquet`(KPL 赛事) 的 ban_count 分布：{4: 6383, 5: 3463, 3: 8, 0: 3}。KPL 与大盘是不同 BP 顺序，不能混用。
- **负结果**：巅峰数据 `pvpType=5, battleType=32, mapName=巅峰赛` 全部为单一值，**没有排位(同时 ban5)对局**。因此本数据**无法**比较'巅峰 3+2'与'排位 同时ban5'的 ban/pick 分布差异——Q9 在本数据上不可回答。
- 深挖：(a) 是否 battle_index 编码模式？检查显示它随对局实例变化但不是模式标识（1–4，疑似局序号/批次），且与 pvpType 无交叉；(b) fresh 也只有巅峰局；(c) KPL 侧 ban_count 字段证实赛事另有 2+3/4+? 结构，但按宪章只读、不当大盘用。→ 结论：排位状态机只能按宪章规格实现（见 src/bp_state_machine.py），**未经数据验证**。
