# 预注册：2026-11 真实逐手 BP 的 forward OOS 复验（结果前写定，轮 4）

> 数据源：`<external-winrate-project>/data\history\20260004\matches\202611*.json`。
> `bp_list` 是**真实时序**（`is_ban_or_pick`: 0=ban, 1=pick；camp1=blue），顺序恰为
> `build_sequence(5)`：4禁→6选→6禁→4选。8 场完成系列赛，44 局完整 BP，3 局第 7 局盲选无 bp_list（排除）。
> 转换器 `scripts/build_november_games.py` → `data/processed/games_with_nov.parquet`。
> 这是本项目第一次真正的**时间外、真实逐手标签**评测。

## 1. 数据完整性前置（必须先过）

- 44 局、880 决策、8 系列赛、0 skip（`replay_conflict=0`）；
- 全局 BP 已用池跨局传递正确；合法率 0 违例；
- 历史 `games.parquet` 未被改写，只生成新文件。

## 2. 信息纪律

- 每个决策的 `as_of_date` = 该局真实日期，所有频率统计只含**严格早于该日期**的对局（窗口 = 60 天）；
- 学习类模型训练冻结在 `2026-09-01`（与 test 时完全一致）；
- 91m 快照冻结在 `2026-11-01`（滞后 ≥2 天）；
- 近期窗口会随 11 月逐日更新——这是合法的在线观测，不是未来信息。

## 3. 算法与设置

- split=forward, sample=100000, seeds=42/43/44/45, n-boot=5000；
- 算法：`uniform_legal`, `meta_prior`, `recent_window_prior`, `team_conditional_recent`,
  `dron_opponent_embed`, `psro_lite_br`, `masked_bc`, `listnet_hero_id`, `behavior_transformer`,
  `one_step_rosmo`, `gumbel_mcts_lite`, `pimc_determinization`, `ilp_lineup`, `cpsat_lineup`,
  `series_dp_full`；
- 输出 `reports/bench_forward/`。

## 4. 假设与判据（不得事后改阈值）

**H1（冠军保持）**：`recent_window_prior` 对 `meta_prior` 的 ΔTop-3 > 0 且 ΔNLL < 0，
双指标 CI 不跨 0。
**H2（没有被超越）**：任何算法相对 `recent_window_prior` 的 ΔTop-3 CI 上界 ≤ 0。
**H3（对手信号复制）**：`dron_opponent_embed` 对 `meta_prior` 的 ΔTop-3 > 0（CI 下界 > 0）。
**H4（校准复制）**：`listnet_hero_id` 相对 `masked_bc` 的 ΔNLL > 0（CI 下界 > 0）。

全部为与真实教练逐手动作的一致率，不是胜率；代理价值算法仍为 MECHANISM TEST ONLY。

## 5. 边界

- 只有 8 个系列赛 / 44 局 / 11 月前 8 天；单一赛事 20260004；
- 第 7 局盲选 3 局无 bp_list，不进入本轮（盲选条件仍是合成的）；
- 若 H1 失败，必须报告冠军在 forward 上失效，不得用 test 结果遮盖。
