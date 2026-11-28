# 预注册：全 2026 年总（20260004）无策 D4.0 三模型配对盲测

> 版本 V1，冻结于 2026-11-24。本文只授权在 `20260004` 全赛事上做一次**诊断性**配对比较；
> 不构成独立外部验证、不改部署、不产生胜率或因果结论。
> **执行门禁**：`--stage dryrun` 完成并给复核前，禁止调用无策接口。

## 1. 问题与主终点

同一批 coaches' BP 决策状态下，比较三条线的推荐与教练实际动作的一致率：

1. 无策 BP Pro 3.0 / D4.0（外部黑盒网页接口）；
2. **v29np**：当前部署 selector（ban = `selector_v29_ens_ban.pt` attn，pick = `selector_v29np_ens_pick.pt` MLP，8-seed，Top-15 union 受限池）；
3. **A05**：Research Lab 冻结检查点 `reports/a05_ablation/models/full__fixed__fixed_8/seed_42.pt`（full 特征、fixed 顺序、fixed epoch 8、seed 42，全合法池）。

**主终点**：整体 / 全决策的 **Top-3 一致率**（教练动作是否落在系统推荐前三）。
**主对比**（统一 treatment − control）：`v29np − 无策`、`A05 − 无策`、`A05 − v29np`。

## 2. 数据、状态与标签

- 语料：`data/processed/games.parquet`，`league_id=20260004`，**165 局 / 3,300 个决策 / 41 个系列赛**，日期 2026-10-02 ～ 10-27（144 BO5 + 21 BO7）。这是赛事全部，不是抽样。
- 状态重建：`src/kplbp/bench/tasks.py::TaskBuilder`，`TaskSpec(split="test", bo=0, ban_count=0, global_bp=True, blind_game7=False, as_of_date="2026-10-31")`，按 `build_sequence` 模板把历史集合还原成逐步状态；Fearless 跨局池归属队伍并按当局蓝红侧映射。
  - **已知口径**：历史归档只存最终英雄集合，模板固定槽位顺序；同一 (动作, 方) 块内顺序不可辨。这是本项目 20260004 全部离线实验的既有口径，三方使用同一批重建状态，因此是公平对照，但**不等于真实时序 BP 回放**。
  - 无 `prematch_games_raw.jsonl`（外部归档缺失），三方均不使用选手/队伍隐私信息；v29np 按 11-19 盲测的 **unknown-player embedding** 路径打分，无策侧接口也不传队伍/选手。
- 动作空间：共同 **124 英雄池**（`data/models/feature_spec_full.json`）。A05 检查点带 133 英雄，打分时把输出限制在 124 交集后取 Top-K；实测 3,300 个教练动作全部落在 124 池内。
- 时间条件：v29np 的 `runtime.current_date = task.as_of_date`；patch descriptor 按 as-of 取；91m meta 快照按 `as_of−2d` 严格滞后。A05 不消费 meta rate；无策为黑盒，不保证其口径。

## 3. 模型侧执行

| 系统 | 产物 | 候选池 | 打分口径 |
|---|---|---|---|
| 无策 D4.0 | `https://wucebp.top/api/ai/decide` | 接口返回 `decisionMeta.topCandidates`（通常 5～10） | 与 `scripts/bo7_blind_20261119.py` 完全相同的请求体与阶段字段；`seriesUsage` 传系列赛已用池，`seriesRoundNumber`=局号，`decisionSerial`=步号+1；0.3s 间隔低频调用；空候选/异常各重试一次，仍失败则记为缺失，只进入各自可用全量、不进入配对集 |
| v29np | 两个冻结 checkpoint | base v12 Top-15 ∪ v9 Top-15（17～20 个候选，受限池） | `SelectorAssist.topk(state, k=8)`；全零 player-pool + 全零 ids/roles（复现 11-19 口径）；记录每个决策的候选覆盖 |
| A05 | `full__fixed__fixed_8/seed_42.pt` | full legal pool ∩ 124 | `TransformerPolicy.predict(task)` 后按分数降序取 Top-8；单 seed |

保守声明：v29np 是**受限池**模型，A05 是**全合法池**模型，两者数字不可直接横比为"模型能力"；本报告只把它们分别与同一无策配对，并明确标注池口径差异。

## 4. 指标与统计

- 逐决策：`rank = index(actual in top)+1`，未命中记 miss；Top-1 = rank==1，Top-3 = rank≤3。
- 汇总：micro（逐决策等权）为主；另报 Ban/Pick、BO5/BO7、g1/g2+ 分层的描述性结果。
- 配对 bootstrap：按 `series_id` 整簇有放回抽样（41 个 cluster），**4,000 次，seed=42**；所有对比臂在同一 draw 上重算，保持配对；报告 percentile 95% CI。
- 多重比较：三个主对比的 Top-3 构成一个 Holm 家族（α=0.05）；Top-1 与分层结果只报估计与 CI，不参与确认性判定。
- 无策空响应：分别报"各自可用全量"与"共同可配对子集"；配对 CI 只基于共同子集。

## 5. 判定与结论权限

- 若某对比的 Top-3 差为正且 Holm 调整后 CI 不跨 0 → 支持"该线在本赛事状态集上更接近教练动作"。
- 若 CI 跨 0 → 只报点估计，不宣称优劣。
- 任何结果都**不能**表述为胜率、"AI 打败教练"或线上因果增益。
- 数据集状态：`reports/version_integrity/rolling_build_report.md` 记录 `dataset_quality=degraded`（gate PASS、无一 BLOCK 告警但 `verify_manifest=FAIL`）。因此本报告为 **DIAGNOSTIC**，不进入 ACTIVE 主结论、不改部署；若要升级为正式结论，需先完成版本契约认证。
- A05 只有 1 个 seed；v29np checkpoint 无训练语料 validity provenance（记为 unknown）；这些写入 caveat，不用"跨 seed 稳健"之类措辞。

## 6. 执行门禁与产物

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python scripts/wuce_nianzong_20261124.py --stage dryrun     # 不联网；冻结队列 + 双模型 smoke
# 确认后：
python scripts/wuce_nianzong_20261124.py --stage states
python scripts/wuce_nianzong_20261124.py --stage ours
python scripts/wuce_nianzong_20261124.py --stage wuce       # 唯一联网阶段，约 1～1.5h
python scripts/wuce_nianzong_20261124.py --stage report
```

产物目录：`reports/wuce_nianzong/`（`dryrun.json`、`states.json`、`ours.json`、`wuce_raw.json`、`report.json`、`report.md`、协议 SHA、代码/数据 provenance）。
接口仅用于本次低频盲测，不进入训练管线；原始状态与 JSON 一律不改写。
