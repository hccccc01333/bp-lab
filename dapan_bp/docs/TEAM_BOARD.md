# 大盘 BP 研究 · 团队任务板

> 2026-11-23。团队并行研究的分工与输出路径。每人只写自己名下的文件，避免冲突。

## 数据（都在 dapan_bp/data/processed/，从 KPL 侧复制的副本）

- `player_bp_peak.parquet`：62,780 行逐手 / 3,063 局，巅峰 2003–2497 分，2026-10→11
  - 列：team, kind, order, hero_id, hero_name, team_ban_cnt(=3), bp_complete, global_order(0-19), phase, battle_ts, masterScore, target_won, winCamp, AcntCamp, player_hash 等
- `peak_bp_fresh.parquet`：93,760 行 / 4,688 局，2026-10-18→11-19
  - 列：game_key, date, hero_id, team, kind, target_won, master_score
- `dapan_prior.parquet`：94 英雄，all/peak/top/match 四段位的 win/pick/ban/t_rank
- `heroes.parquet`：英雄表（id/name/role）
- `games.parquet`：**KPL 赛事，只读对照**，不当大盘数据用
- `data/kb/`：官网关系/能力/分路/老英雄表
- `reports/91m_matchups.md`：巅峰千强同分路对位表（n≥200）

## 分工（4 条线并行）

| 线 | 负责 | 输出文件（只写这些） |
|---|---|---|
| D1 | 大盘阵容价值模型：强度口径对比、AUC、信号时效、阶段 head、大盘 vs KPL | `reports/D1_*.md`, `findings/D1_*.json`, `scripts/d1_*.py` |
| D2 | 大盘 BP 决策规律：ban/pick 分布、以抢代 ban、对手下一手、分路 | `reports/D2_*.md`, `findings/D2_*.json`, `scripts/d2_*.py` |
| D3 | 组合与克制：KPL 组合/克制库、大盘组合、迁移性、对位表验证（重点） | `reports/D3_*.md`, `findings/D3_*.json`, `scripts/d3_*.py` |
| D4-D6 | Meta 动态 + 英雄池 + 三种 BP 顺序状态机 + 顺序审计 | `reports/D4_*.md` ~ `reports/D6_*.md`, `findings/D4_*.json` ~, `scripts/d4_*.py` ~ |

## 共同要求

1. 先读 `CONSTITUTION.md`：**不改 KPL 侧任何文件**，只读引用或复制。
2. 实际跑代码得到数字，**不编造**。报告里写清样本量、时间窗、口径、是否 as-of。
3. **负结果挖到底**：得到负面结论后，继续问"为什么负、什么条件下负、是否口径问题、换角度能否成立"。
4. **正结果也要审**：查泄漏、过拟合、口径错配。
5. 每条结论写入 `findings/` 账本（正/负/待验证 + 口径 + 出处）。
6. 用 `.venv_llm/Scripts/python.exe`（绝对路径）跑脚本。
