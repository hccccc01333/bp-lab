# P1 冷启动因子拆分（预注册）

## 1. 目标与唯一主比较

在固定数据、模型、任务预算、batch 顺序和 seed 的条件下，拆分“近期数据增多”与
“真正新英雄标签曝光”两种可能机制。五个确认性臂共用同一 2026-11 盲测 cohort。

- **唯一主终点**：真正 cold 子集上的 micro Top-3。
- **主对比**：`cold_only − matched_old_only`。
- **次对比**：`recent_only − baseline`、`full_extension − baseline`。
- 全 880-decision cohort 的 Top-3/Top-1/NLL/ECE，以及 cold 子集的其余指标，
  作为共同次终点；series-macro 是独立敏感性分析。

未匹配的 raw full-extension 只作描述性敏感性，不进入确认性对比或 Holm 校正。

## 2. 真正 cold cohort 的定义

严格使用独立上线日期证据
`data/external/hero_launch_dates/hero_launch_dates.csv`，同时满足：

1. hero 在当前 benchmark 动作空间内；
2. `launch_date` 可解析、精度为 `day`；
3. `launch_date > 2026-09-01`（严格晚于 baseline cutoff）；
4. 证据置信度 `confidence >= 0.5`；
5. source 不是 proxy first-use / games first-use / heroes first-year。

缺失日期、月份精度、低置信度、`heroes.parquet.first_year` 或“首次在比赛中出现”
均**不**算 cold。当前 133-hero 动作空间中只有 **hero 138（王维，2026-09-23）**
满足；CSV 中的 hero 646 虽在 cutoff 后上线，但不在当前动作空间，故排除。

盲测 cold 子集由 expert hero 是否为真正 cold 定义，不能由预测结果或人工挑样本定义。
当前真实数据审计：全 cohort `n=880`；cold 子集 `n=10`，覆盖 `7` 个独立 series。

## 3. 匹配旧英雄对照（仅用训练信息）

对每个 cold hero：

1. 候选项必须同 role、已有独立验证的上线日期且不晚于 cutoff；
2. baseline expert 标签数至少 100，extension expert 标签数至少 1；
3. 按 `|log1p(extension_count_control) − log1p(extension_count_cold)|` 升序，
   再按 baseline 标签数降序、hero id 升序，取前 3 个旧英雄；
4. 从这些旧英雄的 extension 任务中，为每个 cold extension 任务做**一对一**
   minimum-cost 匹配，不允许重复使用同一任务；
5. 匹配成本优先最小化
   `(phase, side, game_index, hand_index, bo, ban_count)` 的不匹配数，
   其次最小化日期差，最后用固定候选顺序打破平局。

该流程只读取 baseline/extension 训练任务、role 和上线日期，**不读取盲测标签或结果**。
当前数据按上述规则冻结的 control hero 为：

| hero | 名称 | role | 上线日期 | baseline 标签 | extension 标签 |
| --- | --- | --- | --- | ---: | ---: |
| 179 | 女娲 | 中路 | 2017-11-21 | 803 | 53 |
| 515 | 嫦娥 | 中路 | 2019-01-19 | 252 | 17 |
| 136 | 武则天 | 中路 | 2015-08-14 | 480 | 64 |

31 个 cold extension 任务得到 31 个不重复旧英雄任务；17 个六字段上下文完全匹配，
平均日期差 2.94 天，最大 13 天。实际 frozen ids 与逐任务匹配 audit 均写入
运行产物的 `protocol.json`。

## 4. 五个确认性臂

设 baseline 原始任务数为 `N=44,188`，extension 新增任务数为 `3,660`，
真正 cold extension 标签数为 `c`（当前 `c=31`）。

| arm | 构造 |
| --- | --- |
| `baseline` | 全部 cutoff 前任务，保持 V4 原始顺序，`N`。 |
| `recent_only` | recent-upweight：删最老 3,660 个 baseline 任务，并把**已存在的**最新 3,660 个 cutoff 前任务重复一次；不是独立新增近期标签，完整记录 repeat audit；`N`。 |
| `cold_only` | baseline 加全部 cold extension 任务，再删最老 `c` 个非 cold baseline 任务；`N`。 |
| `matched_old_only` | baseline 加与 cold 任务一对一匹配的 `c` 个旧英雄 extension 任务，再删最老 `c` 个非 control baseline 任务；`N`。 |
| `full_extension` | 从 raw 47,848 任务按 `year × phase × side` 分层、固定 seed=42、largest-remainder 精确抽样到 `N`。 |

说明：

- cold-only / matched-old-only 的裁剪数是 `c`，不是 3,660。只有这样两者才同时回到
  共同预算 `N`；3,660 仅用于 recent/full 的替换 slot。
- 所有臂保留各自已有的目标英雄 baseline 标签；裁剪只作用于非目标任务。
- 所有任务按 raw full corpus 的 canonical index 稳定排序；重复任务保留并排序。
  `shuffle_train=False`，因此共同任务在不同臂中的相对 batch 顺序一致。
- `raw_full_extension` 使用全部 47,848 任务，作为第六个、明确标注的描述性臂。

## 5. 模型、预算与随机性

- 模型：`A05_transformer` V4 超参数：`d_model=32, n_layers=1, nhead=2,
  max_len=12, lr=0.001`。
- 五臂共同：`N=44,188`、`batch_size=32`、`epochs=8`。
- 每 epoch batch 数：`ceil(44,188 / 32) = 1,381`。
- **实际 optimizer updates（含尾批）= 1,381 × 8 = 11,048**。
- `floor(44,188 / 32) × 8 = 11,040` 仅作为辅助审计值，不是实际 updates。
  （早期说明曾误写为 11,047；该值既不是 floor，也不是实际 updates，现已更正。）
- raw full 描述性臂：`47,848 / 11,968 actual updates`。
- seeds 固定为 `42, 43, 44`；同一臂跨 seed 使用完全相同的任务选择与顺序。
- 分层抽样 seed 固定为 42；bootstrap seed 固定为 42。
- `early_stopping=False`；validation 不参与选模。五臂使用同一 extension-window
  validation（2026-10-20 至 2026-11-01，420 decisions）与同一 blind test，
  避免 val/test cohort 差异或 validation 与 extension 训练重叠。
- 不读取 archived A01，也不 fresh-fit A01；脚本直接构建任务并拟合 A05，
  因此不依赖正在修复的 runner baseline fallback。

## 6. 评价指标

每个决策从 full-legal-pool 概率分布计算：

- Top-1、Top-3：expert hero 是否位于降序候选第 1 / 前 3；
- NLL：`-log p(expert)`，下限截断到 `1e-12`；
- confidence：最大候选概率；
- ECE：10 个等宽 confidence bin 的 pooled calibration error。

`Prediction` 接口保证 `candidate_ids/scores` 按分数降序排列；报告会断言分数单调不增，
并在存档包含 `ranking` 时校验其与排序候选一致。

- **micro**：对所有决策等权。
- **series-macro 敏感性**：先在每个 series 内计算指标，再对 series 等权平均；
  ECE 先在 series 内按 10 bins 计算，再 macro 平均。

Top-1/Top-3 越高越好；NLL/ECE 越低越好。所有 contrast 的 delta 始终是
`treatment − control`，不随指标方向翻转。

## 7. 不确定性与多重比较

- 对整条 `series_id` 做有放回 cluster bootstrap，保留 series 内全部决策。
- 每个 bootstrap replicate 中，两个配对臂使用同一组 series draws；
  三个 seed 也使用同一组 draws，先得到每个 seed 的 delta，再对固定 seed 取均值。
- micro ECE 在重抽样内重新计算，不把 ECE 当作逐决策可加损失。
- 默认 `B=2,000`，报告 percentile 95% CI。
- 双侧 bootstrap p：两个单尾各用 `(count + 1)/(B + 1)` 修正，取两倍较小尾概率并截断到 1。
- Holm 校正分别在四个家族内进行：
  `cold × micro`、`cold × macro`、`all × micro`、`all × macro`；
  每个家族为 `3 contrasts × 4 metrics = 12` 个检验。
- **主 adjusted p** 来自 `cold × micro` 家族中的
  `cold_only − matched_old_only` 的 Top-3 检验。

## 8. 功效门槛与结论规则

预注册最小 cold 子集门槛：

- `n >= 8` 个 cold decisions；
- `>= 8` 个独立 cold series。

当前真实数据为 `n=10, series=7`，因此主比较必须标记为 **underpowered**。
即使点估计或 bootstrap p 看起来有利，也只能报告 estimate/CI，不能宣称确认性效应；
也不得把不显著解释为“无机制”。

## 9. 运行命令

环境：项目根目录、已安装 `.venv_llm`。所有命令建议设置
`PYTHONDONTWRITEBYTECODE=1`，避免在工作区外生成 bytecode。

### 默认 dry-run（不训练、不写文件）

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
venv_llm/Scripts/python.exe -m research.experiments.cold_start_factorial
```

### 正式五臂 × 三 seed（另含 raw full 描述性臂）

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
venv_llm/Scripts/python.exe -m research.experiments.cold_start_factorial --run
```

默认输出目录：`reports/cold_start_factorial/`。

### 真实数据 smoke（明确非确认性）

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
venv_llm/Scripts/python.exe -m research.experiments.cold_start_factorial `
  --run --smoke --out-dir reports/cold_start_factorial_smoke
```

smoke 固定 `N=512, epochs=1, seed=42, replacement_slots=64, B=100`，省略 raw full。
可用 `--max-train-tasks/--epochs/--replacement-tasks/--seeds/--n-boot` 显式覆盖；
任何非默认预算都必须标记为非确认性。

### 只重算报告

```powershell
venv_llm/Scripts/python.exe -m research.reports.cold_start_factorial `
  --input reports/cold_start_factorial --write
```

## 10. 产物与审计

`reports/cold_start_factorial/` 包含：

- `protocol.json`：预注册、git provenance（commit/dirty/source hash/依赖版本）、
  数据 provenance、cold 证据、control 选择、逐任务匹配、五臂预算与 repeat audit；
- `cohort.parquet`：冻结的 880-decision cohort 与 cold 标记；
- `arms/<arm>/seed_<seed>/config.yaml`、`predictions.parquet`、`metadata.json`
  （每个 metadata 复用 execute 启动时的同一 git provenance snapshot）；
- `runs.json`、`decision_metrics.parquet`、`metrics.csv`、`contrasts.csv`；
- `results.json`、`report.md`。

每个 arm 的 audit 记录任务数、unique/repeat 数、最大重复次数、顺序 SHA-256、
batch/epoch、实际 updates、floor updates、首末日期、cold/control 标签数。
报告加载时会再次校验所有 arm/seed 的 blind decision 顺序完全一致。

若一次运行早于 provenance instrumentation，则报告阶段补录 **post-run snapshot**，
并在 protocol/metadata 明确标注；这种 snapshot 不应当作 run 启动时的源码快照。

## 11. 解释边界

- 该实验衡量教练动作一致性与概率质量，不是胜率或线上因果增益。
- 当前只有一个真正 cold hero、10 个 cold decisions、7 个 series；结论天然受限。
- 旧英雄匹配只能平衡 role、训练标签量和可观测上下文/日期，不能平衡未观测英雄特性。
- recent-upweight 的重复任务是有意设计，代表“更多近期曝光”，不是额外独立样本，
  也不是纯 recent-window 子集。
- raw full 的 47,848-task 结果不能与 44,188-task 确认性臂直接当作同预算效应比较。
