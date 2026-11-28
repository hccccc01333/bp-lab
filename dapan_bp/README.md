# 大盘 BP 研究区 / Dapan BP Research Zone

> 面向**巅峰赛（千强 / 千强以下）、排位**的普通玩家 BP 研究。
> 独立于 KPL 赛事研究，物理隔离在 `dapan_bp/`。规则见 [CONSTITUTION.md](CONSTITUTION.md)。

## 开始之前

- **死规矩**：不改 KPL 侧任何文件；借用只能只读引用或复制一份到本区。
- 数据副本在 `data/processed/`、`data/kb/`，都是从 KPL 侧复制来的，可自由分析。
- 研究计划（继承版）：[docs/research_plan_inherited.md](docs/research_plan_inherited.md)。

## 总入口（先读这里）

- **[最终综合报告 D1–D15](reports/SYNTHESIS_FINAL.md)** —— 三轮深挖全部成果、最硬数字、正负结果、BP 助手裁决
- **发现账本**：[findings/LEDGER.md](findings/LEDGER.md) —— 每条带口径与出处，负结果写"为什么负"
- 阶段报告：[第一阶段](reports/SYNTHESIS_PHASE1.md) · [第二阶段](reports/D11_batch_bias.md) · [第三阶段](reports/D15_three_layer_bp.md)

## 研究板块（全部完成）

| 板块 | 问题 | 结论 |
|---|---|---|
| D1 阵容价值模型 | `P(win)` 建模、AUC、时效 | ✅ 零信号（AUC 0.51） |
| D2 BP 决策规律 | ban/pick 规律、对手预测、分路 | ✅ 顺序固定、追热度 |
| D3 组合与克制 | KPL 组合/克制库、迁移性 | ✅ 不可迁移（0/79、0/20） |
| D4 Meta 动态 | 漂移、强势口径 | ✅ 周漂移不可估、胜率是噪声 |
| D5 玩家英雄池 | 池子分布、覆盖度 | ✅ 执行者不可识别 |
| D6 BP 顺序状态机 | 三套状态机 | ✅ 全量回放 7,666/7,666 |
| D7–D9 | 实力主轴 / 下一手 / 口径审计 | ✅ 实力作废；下一手 ~10%；口径纠错 |
| D10–D13 | ban 共识 / 批次偏差 / KPL 扩散 / 外验证 | ✅ 全负结果挖到底 |
| D11补–D15 | 教练克隆 / 命中提升 / 三层原型 | ✅ 教练风格可学 20%/39%；克制层有害 |

## 成果

- **综合报告**：[reports/SYNTHESIS_FINAL.md](reports/SYNTHESIS_FINAL.md)（总入口）、[reports/SYNTHESIS_PHASE1.md](reports/SYNTHESIS_PHASE1.md)（第一阶段）
- **发现账本**：[findings/LEDGER.md](findings/LEDGER.md) —— 每条带口径与出处，负结果写"为什么负"
- 逐线报告：`reports/D*.md`（35+）、`findings/D*.json`（60+）、`scripts/d*.py`（95+）
- 状态机：`src/bp_state_machine.py`（纯 Python，12 单测通过，全量回放 7,666/7,666）
- 阶段任务板：[第二阶段](docs/TEAM_BOARD_PHASE2.md) · [第三阶段](docs/TEAM_BOARD_PHASE3.md)

## 头号口径陷阱

**`target_won` 是抓取账号视角的局级标签，不是队伍胜负。** 直接用它算胜率/组合榜/AUC 全错；
正确口径用 `winCamp`(1=blue)，fresh 数据需 join peak 还原（仅 2,976/4,688 局可还原）。
见 LEDGER [X-01](findings/LEDGER.md)。

## 发现账本（续）

- 正向结果 / 负向结果 / 待验证，统一记入 `findings/`，每条带口径与出处。

## 数据快照

- `player_bp_peak.parquet`：62,780 行逐手 BP，巅峰 2003–2497 分
- `peak_bp_fresh.parquet`：93,760 行逐手 BP（game_key / date / hero_id / team / kind / target_won / master_score）
- `dapan_prior.parquet`：94 英雄大盘先验（all/peak/top/match 四段位）
- `games.parquet`：KPL 赛事 9,857 局（**只读对照**，不在本区当大盘数据用）
