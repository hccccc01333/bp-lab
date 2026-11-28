# 预注册协议：selector 训练窗口结论在 2026-11 OOS 上的 forward 复验

> 状态：**预注册（运行中前写定）**。本报告的设计、固定集、唯一变量、指标、判定规则与边界均在
> 运行任何结果数字之前写定，事后不修改。结果见
> `reports/selector_forward_oos_results.md` / `.json`（由 `scripts/experiment_selector_forward_oos.py` 生成）。
> 写定时间：2026-11-20（Asia/Shanghai）。

## 1. 问题与判定边界

- 背景：`docs/selector_window_sweep_protocol.md` 在固定 test=2026-10 上发现短窗口优于全历史
  （pick Top-3：M1 一月窗 44.97% vs FULL 全历史 43.09%；ban：M1 50.33% vs FULL 49.30%），
  但只覆盖 10 月单一 test。该协议末尾明确写「必须在 2026-11 forward OOS 上重新冻结验证」。
- 本轮唯一要回答的问题：**在 2026-11 的独立比赛上，短窗口 M1 是否仍优于全历史 FULL？**
- 主对比：**M1 − FULL**（注意与 sweep 的 M2−M1 不同；这里直接复验「短 vs 长」结论本身）。
- **正向复验判定规则（运行前固定）**：pick 阶段主指标 Top-3 同时满足
  (a) Δ = M1_top3 − FULL_top3 > 0，且
  (b) 决策级配对 bootstrap 95% CI 下界 > 0。
  两条同时成立记为「正向复验」；否则记为「未复验正向增益」（包括 Δ≤0 或 CI 下界≤0）。
  Top-1 与 ban 阶段为次要/探索性诊断，不参与主判定。
- 这是**预注册的研究性复验，不是部署变更**；本轮不改 v29np 部署、不改任何既有文件。

## 2. 固定集与数据

- **test（2026-11 OOS）**：8 个大场（match_id 2026110101..2026110801），由
  `reports/bo7_blind_states_oos.json` 的逐 step 状态重建为合成 games 行。
  - 每个 game 的最终 picks/bans 由该 game 全部 20 个 step 的 `actual`（中文英雄名）重建；
    中文名 → hero_id 用 `data/processed/heroes.parquet` 的 `hero_name → hero_id`。
    已核验：姓名映射得到的 id 与状态内 `_blue/_red_picks/_bans` 完全一致；状态里存的是
    **动作前**状态，故最后一步的 pick 必须额外并入（已核验）。
  - 合成行字段：`picks_blue/picks_red/bans_blue/bans_red`（英雄 id，按 KPL 规范序列顺序）、
    `date`（由 match_id 推得 2026-11-0x）、`match_id`、`game_no`、`bo=7`、`ban_count=5`、
    `series_score_blue_before/red_before`（取状态 `_score`）、
    `blue_team_id/red_team_id`（每场占位 id，保证跨 game 的 fearless used 正确累计）、
    `blue_win=0.5` 等占位胜负字段。动作标签取自状态 `actual`，不用占位胜负推导。
  - 已核验 OOS step 的 (side,type) 顺序与 `DraftState(sequence_template="kpl")` 的 20 步序列逐项一致。
  - 重建后校验：逐决策 `data["test"]["actions"]` 必须等于对应 step `actual` 的 hero_id 在
    HeroTable 中的位置；不一致则中止并记为失败（不产出数字）。
- **train / val**：仍用原 `data/processed/games.parquet`（截止 2026-10-27）：
  - 复验的 train 窗口结束统一 2026-08-01（与 sweep 一致），val = 2026-09-01..10-01。
  - train/val 的 base logits 直接复用冻结 cache `runs/selector_v25_cache_fullhist.pt` 的
    `logits12/logits9/meta/rel/banrel/hits12/hits9`（train 61020 行 / val 780 行），与 sweep 完全同口径。
- **test 的 base logits（关键差异，两臂完全一致）**：冻结 cache 只覆盖到 10 月，没有 11 月行。
  因此按 `evaluate_selector_v25.py` 的 `v12_logits`/cache 构造逻辑，用同一组冻结模型
  （v12 ppo `runs/agent_kpl_v12_patch/policy_ppo.pt`、v12 seq `runs/bc_seq_v12a42/a43`、
  v9 seq `runs/bc_seq_v9a42/a43`）在合成 11 月 data 上逐行计算 logits12/logits9，
  再按相同 alpha（rel 0.16 / banrel 0.08 / meta 0.40）叠加先验，并按同种子做 sample_hits。
  11 月日期若超出 91m daily 覆盖，meta 先验为 0——但**所有臂使用完全相同的 11 月 base logits 与特征**，
  不影响 M1−FULL 的配对差。
- **hero table**：`build_table(games, "2026-11-01", 42, ...)`（即截至 10 月的全部历史，11 月 OOS 不参与建表），
  与 v27/sweep 同法。候选池 wide + 分路构成 + drop player（v29np），沿用 sweep 脚本的
  `build_rows_for_pool("wide", ...) + append_composition + drop_player(v, 6)`。
- **本机无 `prematch_games_raw.jsonl`**：v29np 的 drop_player 使空玩家上下文等价（已有协议论证）。
  运行时传空 jsonl 占位 `--raw-games`。

## 3. 臂（唯一变量 = 训练窗口起点，结束统一 2026-08-01）

| 臂 | 训练窗口 | 说明 |
|---|---|---|
| **M1（主）** | 2026-07-01 .. 2026-08-01 | 与 sweep 中「短窗口优于长窗口」结论一致的短臂（1 个月） |
| **FULL（基线）** | 2024-10-01 .. 2026-08-01 | 全历史负对照 |

- 2 seeds（42 / 43）+ **概率集成**（v27 同法：每 seed 分数经 softmax 后按候选维平均）。
- 训练超参完全沿用 sweep：epochs=200、patience=50、lr=1e-3、wd=1e-3；pick 用 MaskedMLP。
- 唯一变量是训练窗口起点；候选池、base logits、hero table、val/test、超参、seed 全部不变。
- 指标：Top-1 / Top-3；配对差与 95% CI 用 v27 的 `paired_delta`（决策级配对 bootstrap，2000 次），
  与既有窗口消融同口径（非大场聚类，属已知局限，见 §4）。

## 4. 边界与限制

1. **重建可能丢信息**：逐 step 状态是「动作前」快照，最后一步需要额外并入；series score 来自 `_score`，
   胜负为占位值（推理与动作标签都不依赖真实胜负）。若重建行无法产出合法推理行，记为阻塞并如实报告，
   不用 10 月结果冒充 11 月。
   1a. **已核实的规则差异与处理**：标准 `DraftState.legal_mask` 禁止「跨局 ban 对手先前 pick」与
   「fearless 重复 pick」，而盲态 OOS 回放允许这两类动作（7/8 个大场各含至少 1 个）。为忠实重建
   状态，推理行的合法性掩码只约束**本局内**的 picks/bans；跨局 used 集合仍保留在观测特征中
   （`feats[:,5:7]`、`len(own/opp_used)`），与 OOS 快照一致。所有 880 个决策的动作标签逐条校验
   `actions == actual 的 hero 位置` 通过。该处理对 M1/FULL 两臂完全相同，不影响配对差。
2. **单评委 / 单月**：只复验 selector 一个评委、只覆盖 2026-11 一个月的 8 个大场；正向也只是研究证据，
   不构成跨月泛化证明。
3. **配对 bootstrap 是决策级**（每场 10 个 pick 决策），未做 series 聚类；同一 big game 内决策相关，
   CI 可能偏窄（与既有窗口消融同口径，属已知局限）。
4. **11 月 base logits 需重新计算**（cache 不含 11 月）；用冻结策略逐行生成，与 10 月口径一致但
   不是「缓存原值」。11 月 meta 先验可能因 daily 不覆盖而为 0；两臂完全相同，不影响配对差。
5. 本轮只做 pick 阶段主判定；ban 阶段为可选，若时间成本过高则跳过并在结果中说明。
6. 不修改任何既有文件（README / SESSION / 既有报告 / 既有脚本），只新建本协议、新脚本与新结果文件。

## 5. 产物与复现

```
docs/selector_forward_oos_protocol.md
scripts/experiment_selector_forward_oos.py
reports/selector_forward_oos_results.md
reports/selector_forward_oos_results.json
```

```bash
$env:PY_SITE_PACKAGES='${PYTHON_SITE_PACKAGES}'
.venv_llm\Scripts\python.exe scripts/experiment_selector_forward_oos.py --phases pick
```
