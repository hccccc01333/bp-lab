# D6 大盘 BP 状态机：实现、测试与全量回放验证

## 1. 实现（`src/bp_state_machine.py`，纯 Python 无依赖）
- `BPStateMachine(mode, hero_universe)`：两种模式 `PEAK_3_2` / `RANKED_SIMUL_BAN5`。
- 步序来自数据验证的模板（20 步 / 11 步）；`legal_mask()` 用 Python int 位图表示可用英雄，`legal_heroes()` 列出候选，`apply()` / `apply_simultaneous_bans()` 执行并自动推进。
- 合法性：英雄必须在全集、未被 ban/pick、队伍与当前步一致；同时 ban5 额外校验双方各 5 个、无重复、无跨队冲突。
- PEAK_3_2 的 ban2/pick2 红先手已写进模板（数据 100% 确认）。
- RANKED_SIMUL_BAN5 是**按宪章规格实现**：数据中无排位对局，未经数据验证。

## 2. 单元测试：`12` 个，失败 0，错误 0，全部通过 ✅

## 3. 全量回放验证（真实对局逐步喂给状态机）
- peak：`2,978` 个 game_key 全部回放：ok=2,978, step_mismatch=0, illegal_action=0, incomplete=0。
- fresh：`4,688` 局按行序回放：ok=4,688, step_mismatch=0, illegal_action=0, incomplete=0。
- **回放中发现的两类数据异常（没有掩盖）**：
  - (a) peak 有 149 个 game_key 被多个 logger 重复抓包（每 global_order 出现 2–3 次），回放前按 (game_key, global_order) 去重；否则会误报 step_mismatch。这是采集重复，不是 BP 顺序错误。
  - (b) peak 与 fresh **共同**出现 2 局（0.07%）同一英雄被两队各 ban 一次（hero 509/519）。两套独立数据一致 → 更像该模式允许'重复 ban'，而非单源脏数据。状态机新增 `allow_duplicate_bans` 开关：ban 步允许重 ban，pick 步仍禁止（合法掩码不变）。
- **结论**：处理上述两类异常后，两套独立数据 100% 通过状态机回放；每一步的 (phase,team,kind) 与英雄合法性都被真实对局满足。排位模式无数据回放，只通过单元测试。
