# 数据口径审计：team1/team2 vs camp1/camp2

> 2026-11-18 系统性审计。起因：两个脚本各自独立地出现了"只翻一边"的口径 bug，
> 其中一个（ban 池审计）直接导致我对外报错了赛规 6.2 的结论。本文钉死口径，
> 记录所有脚本的审计结果，作为后续所有建模的前置约定。

## 1. 唯一正确的口径

`prematch_games_raw.jsonl`（`<DATA_ROOT>\data\processed\`）：

| 字段 | 含义 |
|---|---|
| `y` | **team1** 是否获胜 |
| `bans1` / `picks1` / `players1` | **team1** 的 ban / pick / 选手 |
| `bans2` / `picks2` / `players2` | **team2** 的 |
| `camp1_is_team1` | 仅表示 team1 是否为蓝方（camp1） |
| `first_pick_team1` / `last_pick_team1` | 仅表示先后手归属 |

**铁律**：

1. 用 team 口径建模时（`y` 为 team1 胜负），`picks1`/`bans1`/`players1` 原样使用，
   **不得**按 `camp1_is_team1` 翻转标签或特征。
2. 用 camp 口径建模时（蓝方视角），**必须同时**交换 `picks2 → blue` 和 `y → 1−y`
   （team1 非蓝方时），Elo 同理取负。只翻一个 = AUC 掉到 0.50 的纯噪声。
3. `games.parquet` 的 `picks_blue`/`picks_red`/`bans_blue`/`bans_red` 是 **camp 口径**，
   与上面的 raw jsonl 不同，不要混用字段名做判断。
4. `battle_id` / `match_id` 必须用 `dtype=str` 读取，否则 float64 精度丢失导致 join 为 0。

样例验证：`48251408_7_1781676660`，`camp1_is_team1=False`，但 `picks1` 是佛山DRG
（= team1），而 `players.csv` 的 camp 列显示佛山DRG 是红方——`*1` 是 team 不是 camp。

## 2. 审计结果（12 处 camp 标志 + 全部 picks1/bans1 使用点）

| 脚本 | 口径 | 结论 |
|---|---|---|
| `audit_ban_pool_rule.py` | 原用 camp 记账 | **BUG 已修**：26,160 个 ban 的"违规"从 22.06% → **0.12%**；赛规 6.2 成立，环境掩码正确 |
| `train_draft_value_v1.py` | 原按 camp 翻标签 | **BUG 已修**：AUC 0.5914/0.5998（错）→ 0.5791/0.5857（对） |
| `train_draft_value_v2_players.py` / `v3_systems.py` / `fit_draft_value_v2.py` / `test_player_signal_on_simulator_pop.py` | team 口径，无 flag | ✅ 正确 |
| `build_comfort_features.py` | `camp1_is_team1` 把 team→camp | ✅ 正确（L60-61：team1 是蓝方则 blue=p1，否则 blue=p2） |
| `evaluate_rollout_rerank.py` | `blue_is_t1` 把 team→camp | ✅ 正确（L130-137 同步交换 picks/bans/team_id） |
| `train_partial_value.py` / `train_player_value.py` / `train_player_value_asof.py` | team 口径，`y=int(y==1)` | ✅ 正确 |
| `train_partial_value_order.py` | camp 口径（bp_list 的 camp 字段） | ⚠️ 内部一致（picks1=blue, y=blue win），但列名 `picks1` 有误导性；不改以免破坏下游 |
| 其余（约 20 个脚本） | 用 `games.parquet` 的 `picks_blue` | ✅ camp 口径，无 flag 参与 |

## 3. 两个 bug 的共同模式

```python
# 错误：只翻了一边
y = np.where(camp1, y, 1 - y)       # 标签翻成 camp
# 但 picks1 仍是 team1 —— 标签和特征口径不一致
elo = np.where(camp1, elo, -elo)    # 这个翻了，但 bans 没翻

# 正确 A：全程 team
y = g["y"]                          # team1 win
H[i, hidx[h]] = 1 for h in picks1   # team1 picks

# 正确 B：全程 camp，同时翻
blue_picks = picks1 if camp1 else picks2
y_blue = y if camp1 else 1 - y
```

两个 bug 都是"一边用 team、一边用 camp"的混血产物。**排查方法**：拿
`camp1_is_team1=False` 的样例，检查 `y` 的含义和 `picks1` 的归属是否同一视角。

## 4. 对内对外更正

- 先前我说"赛规 6.2 被证伪、22% 违规、环境掩码应删"——**错误**，是我的审计口径 bug。
  正确值是 0.12%，与仓库 `reports/env_rule_ban_pool.md` 的 0.08% 一致。
- v1 价值模型报过的 0.5914/0.5998——**作废**，正确基线 0.5791/0.5857（后续 v2 定版 0.6321）。
- `src/kplbp/env/draft.py` 的 ban 池掩码和 `tests/test_draft_rules.py` **无需改动**。

## 5. 复现

```bash
python -I scripts/audit_ban_pool_rule.py          # -> reports/ban_pool_rule_audit.md
python -I scripts/train_draft_value_v1.py         # -> reports/draft_value_v1.json
```
