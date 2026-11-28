# D1 标签审计：target_won 到底是什么意思

> 2026-11-23。数据来源：`dapan_bp/data/processed/player_bp_peak.parquet`、`peak_bp_fresh.parquet`。
> 复现脚本：`scripts/d1_explore.py`、`scripts/d1_labels.py`、`scripts/d1_probe.py`、`scripts/d1_probe2.py`。
> 结构化结果：`findings/D1_explore.json`、`findings/D1_labels.json`。

## 1. 结论先行

**`target_won` 不是「蓝方赢」**，而是「抓这份数据的账号所在阵营是否获胜」（account-perspective）。
局级胜负必须用 **`winCamp`**（1/2 两个阵营编号）。

## 2. 证据

在 `player_bp_peak` 中，四个字段同时非空的 62,700 行上验证：

| 假设 | 一致率 |
|---|---:|
| `target_won == (acntCamp == winCamp)` | **100.0%** |
| `gameresult == (acntCamp == winCamp)` | 62.6%（gameresult 用 1=胜/2=负 编码） |

`acntCamp × winCamp → target_won 均值` 交叉表（行数）：

| acntCamp | winCamp | 行数 | target_won 均值 |
|---:|---:|---:|---:|
| 1 | 1 | 19,740 | 1.0 |
| 1 | 2 | 11,760 | 0.0 |
| 2 | 1 | 11,660 | 0.0 |
| 2 | 2 | 19,540 | 1.0 |

`team × target_won` 完全对称（blue: 11,710 个 0 / 19,640 个 1；red 同），
说明 target_won 与「这一手属于蓝方还是红方」无关，只与账号阵营有关。
`player_hash` 每局 1 个（2,817/2,971 局），且每个 hash 在跨局中同时出现在两个 team，
进一步说明它是**抓数账号**而非某一手的操作者。

## 3. 局级表构建（口径）

- 按 `battle_ts` 聚合；`winCamp` 取众数（2,967/2,971 局唯一，3 局冲突、1 局全空 → 丢弃）。
- 每个 `global_order` 只保留第一次出现的行（同一局被 1–3 个账号重复抓：154 局有 40 行、14 局有 60 行，
  两份记录 BP 相同、账号视角不同）。
- 要求双方各 5 个 pick → **2,968 局**进入建模；日期 2026-10-18 → 2026-11-10；
  masterScore 2003–2497（有分数 2,678 局）。
- 胜负标签 `y = 1 if winCamp==1 else 0`，全样本 camp1 胜率 **49.70%**（1,475 / 2,968）。
- **camp1 映射为 blue 是命名约定**：V 全程用「camp1 − camp2」差值，全局交换只翻系数符号、不改变 AUC，
  因此该约定不影响任何结论。

## 4. BP 顺序（逐手）

`global_order` 0–19 的阶段映射（去重后每局完整 20 手）：

| global_order | phase | kind | 手数 |
|---|---|---|---:|
| 0–5 | ban1 | ban | 6 |
| 6–11 | pick1 | pick | 6 |
| 12–15 | ban2 | ban | 4 |
| 16–19 | pick2 | pick | 4 |

即巅峰赛 3+2（首轮 6 ban）顺序：6 ban → 6 pick → 4 ban → 4 pick。

## 5. peak_bp_fresh 的标签问题

- 4,688 局 / 93,760 行，每局恰好 20 手，日期 2026-10-18 → 2026-11-19。
- `target_won` 每局唯一，但 `team × target_won` 同样对称（blue/red 各 18,720 个 0 / 28,160 个 1），
  说明也是账号视角；且**没有 acntCamp / winCamp / player_hash**，无法还原局级 camp 胜负。
- 与 `player_bp_peak` 重叠 35 局：fresh 的 target_won 与 peak 的 winCamp==1 一致率 0.571，
  与 peak 的 target_won 一致率 0.486 → 两个数据集来自不同抓数账号，标签不可互推。
- **决定**：D1 胜负建模只使用 `player_bp_peak`；`peak_bp_fresh` 不直接产生胜负标签。
- 补充（来自跨线 LEDGER 的 D2/D3 发现）：fresh 可按 `(gameSeq, gameSvr, relaySvr)` join 回 peak 还原队伍标签，
  但仅 2,976/4,688 局可还原，其余 1,712 局无标签。本次 D1 时间切分无需额外样本，未使用该 join。

## 6. 一个有用的副产品：玩家实力信号

`masterScore` 在 2,680/2,971 原始局有值；`corr(masterScore, target_won) = +0.220`，
即账号分数越高，账号方越可能赢。这条线在 `D1_negative.md` 中展开——它是本次负结果的关键解释。
