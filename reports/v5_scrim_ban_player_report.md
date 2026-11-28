# V5 / ban 训练与 player 特征：完整、修正后的结论

> 研究问题链：①ban能不能训练？②训练赛怎么爬的、对手有没有营地ID、能否扩大爬取？
> ③"KPL项目应该和训练赛一样，看看胜率预测项目的原始爬取"——这条纠正了一处重大判断错误。
> 本文件是修正后的最终结论，取代之前基于错误前提的判断。EXPLORATORY，不报胜率/模型质量。

## 错误与纠正

1. **错判"KPL 没有选手数据"**：此前判断 KPL 侧没有 `prematch_games_raw.jsonl`、
   ban 的 20 维 player 永远为 0。指出胜率预测项目里有原始爬取。
   核实：`<external-winrate-project>/data\processed\prematch_games_raw.jsonl`
   **存在**（37MB，9857 局，9634 局(97.7%)含 `players1/players2`：选手名/hero_id/position/KDA/gold）。
   只是 `KPL_SOURCE_ROOT` 环境变量从没指向它。**该判断正确。**
2. **错报 scrim ban 的 +5pp**：第一版 scrim ban 实验按局随机切分，但 player pool 用了
   全部 82 局（含 test 局英雄）构建 → 时间泄漏 → 虚假的 +5pp。修正为按时间切分 +
   point-in-time pool 后增益消失（见下）。**+5pp 是假象，已作废。**

## 查证：训练赛怎么爬的 / 营地ID / 扩大爬取

- 训练赛 = 游戏内内存抓取 + 截图 OCR（`<scrim-project>`），非爬营地。
- `camp.players[]` 有 20 位**游戏角色ID**（roleId）、选手昵称、heroId、position、KDA。
- **没有营地账号 userId**：`campUserId` 全空，`player_accounts`/`account_player_links` 0 行。
  代码明确（`camp_replay.py:145`）：roleId 不能当 userId 查战绩 → **无法扩大爬取**（链接拿不到）。

## 三组实验的真实结果

### A. pick 增广（KPL + scrim pick，部署 pick 头 drop_player）
- KPL test pick Top-3：0.4527 → 0.4612（+0.85pp），bootstrap CI[−0.0006,+0.0180]，边缘。
- 结论：训练赛 pick 序列有**微弱、不稳健**的正向价值。

### B. ban + player 特征，KPL 真实数据（严格 as-of，部署配置，OOS 10月，1650 ban决策）
| arm | Top-1 | Top-3 |
|---|---|---|
| 空 player | **0.3055** | **0.5321** |
| 真实 player（KPL 9634局选手池） | 0.2994 | 0.5267 |
- bootstrap Top-1 Δ−0.0061 CI[−0.0128,+0.0006]；Top-3 Δ−0.0055 CI[−0.0181,+0.0080]
- **结论：真实 KPL player 特征对 ban 无增益**（0 附近，略负）。

### C. ban + player 特征，训练赛数据（修正时点后，60/11/11 时间切分）
| arm | Top-1 | Top-3 |
|---|---|---|
| 空 player | **0.2614** | **0.4545** |
| 真实 player（仅 train 期历史池） | 0.2159 | 0.4091 |
- bootstrap Top-1 Δ−0.0455 CI[−0.0795,−0.0114]（显著负）；Top-3 Δ−0.0455 CI[−0.1023,+0.0114]
- **结论：时点修正后，player 特征有害**（小样本 + 96 个有效选手池偏稀疏）。

## 最终结论（诚实）

1. **ban 能训练**——数据（KPL 真实选手池 + 训练赛）都具备，技术上没问题。
2. **但"给 ban 喂真实 player 特征"没有可复现的增益**：KPL 严格 OOS 上 0 附近（CI 跨0略负），
   训练赛严格时点上甚至显著为负。之前 +5pp 是时间泄漏假象。
3. **一致解释**：选手英雄池作为静态向量随时间的预测力弱（10月的 ban 用8月前的池已过时），
   空 player 反而没有过时噪声。这与"部署模型 player 全0 也能work"的现象一致。
4. **符合项目纪律**：不宣称 gain；player 特征不应作为默认启用项。

## 局限

- B 实验 pool_cutoff=8月，test=10月，池可能过时；这是严格 as-of 的代价，但正是 OOS 该承受的。
- C 实验仅 11 局测试、96 个有效选手，样本小、CI 宽。
- 训练赛 draft-18(4ban) vs 部署 draft-20(5ban)；B 用 5ban 对齐部署。
- 行为一致性指标，非胜率。三组均为开发性对照，非预注册正式实验，未做多重比较校正。

## 产物

- 数据：`data/processed/scrim_games_draft18.parquet`、`scrim_prematch_games.jsonl`（.gitignore 排除，不外传）
- 真实 KPL 存档在胜率预测项目（外部，未复制进仓库）
- 脚本：`scrim_to_games.py`、`scrim_to_prematch.py`、`scrim_augmentation.py`(A)、
  `scrim_ban_player.py`(C)、`kpl_ban_player.py`(B)
