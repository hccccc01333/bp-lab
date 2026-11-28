# 数据集 / 有效性门禁

## 默认语料

`validity = rework_tier_b` → `data/processed/hero_reworks/games_valid_tier_b.parquet`

| 策略 | 语料 | 保留局数 | 用途 |
| --- | --- | ---: | --- |
| `unfiltered` | `games.parquet` | 9,857 | 敏感性对照（可能含失效决策） |
| `rework_tier_b` | `games_valid_tier_b.parquet` | 2,450 | **V1 默认**；保守大改动关键词，整局作废 |
| `rework_tier_a` | `games_valid_tier_a.parquet` | 500 | 更严格对照；样本太少 |
| `hero_mask_tier_b` | `games_hero_b.parquet` | 9,857 | 未接线：逐英雄 `LEGACY=0` 屏蔽 |
| `soft_tier_b` | `games_soft_b.parquet` | 9,857 | 未接线：按过期英雄数软降权 |

V1 的切分下，tier_b 仍有 2,246 train / 39 val / 165 test 局；
2026-10 测试局全部保留，因此可以用清洗数据做同条件对比。

## 判定口径

`research/datasets/validity.py` 复用 `kplbp.data.hero_reworks.load_valid_from`：
某局 10 个 picks + 7 个 bans 中，任一英雄的最后一次大改动日期晚于该局比赛日期，
则整局作废。tier_b 命中“重做/重塑/玩法升级/定位调整”，tier_a 额外命中
“机制/新增效果/移除效果”。`audit_validity()` 输出分切分的过期局比例、
Top 过期英雄、以及 `meta_rate_asof_leak` 标记。

## 有效性风险：已修复与残余

1. **元特征 as-of 泄漏（V2 已修复）**：`lagged_features.py` 只用 `date <= as_of-2`
   的比赛重建逐决策日 pick/ban 率；`build_benchmark(meta_rate_mode="lagged")`
   替换每个 task 的 `hero_table`，清除 `meta_rate_asof_leak` 并记录 snapshot 日期。
   `full_corpus` 模式仅保留作 V1 对照。
2. **改动公告 ≠ 赛场启用版本**：`modify_time` 是公告时间，可再加 1–7 天缓冲。
3. **版本漂移（V2 仅审计）**：`versioning.py` 用 `hero_version_changes.parquet`
   与 `patch_calendar.npz` 统计近期/未来改动槽位，写入 `version_audit`，不改判定；
   逐英雄赛场版本有效区间仍是 V3 工作项。
4. **分路变更**：`hero_role_patch.json` 记录了 30 个英雄从 `unknown` 填充默认分路；
   分路特征在跨期比较时需固定口径（`heroes_before_role_patch.parquet` 可用）。
5. **启发式误判**：tier_a 可能把纯数值调整当成大改动，删除过多样本。

这些风险必须写进实验记录的 `warnings` / findings，而不是只在口头说明。

## V3 逐决策数据层（2026-11-21）

### 1. 逐英雄 patch 对齐有效区间（启发式，非 ground truth）

`research/datasets/versioning.py` 在 V2 审计之外新增：

```python
from research.datasets.versioning import VersionLedger, audit_version_drift

ledger = VersionLedger.load()
ivs = ledger.patch_aligned_intervals(105, buffer_days=7, major_only=True)
# [{'effective_start': 'YYYY-MM-DD', 'effective_end': 'YYYY-MM-DD'|None,
#   'patch_id': int|None, 'label': str, 'source_change_date': 'YYYY-MM-DD'}, ...]
current = ledger.interval_for(105, '2026-10-15', buffer_days=7)  # 闭区间；无记录返回 None
report = audit_version_drift(tasks, ledger=ledger, use_intervals=True,
                             buffer_days=7, min_interval_days=30)
```

- 语义：`升级` 标签或 `重做/重塑/玩法升级/定位调整` 关键词视为 major，开启新区间；
  连续的 `平衡/增强/降温/空标签` 变更合并进当前区间。`品质升级/修复升级` 不算 major
  （与 `docs/hero_rework_filter.md` 的排除口径一致）。同日多条变更合并成一个边界。
- `buffer_days` 把**公告日期**向前平移来近似赛场启用日：这是可调先验，**不是事实**；
  `patch_id` 只在 `patch_calendar.npz` 覆盖范围内有值，范围外为 `None`。
  这些区间只用于审计，不能替代 tier 判定。
- `audit_version_drift(use_intervals=True)` 保留 V2 全部键，另加
  `n_outside_interval_slots` / `n_short_interval_slots` /
  `n_decisions_with_interval_issue` / `per_split.{n_outside_interval,n_short_interval,n_interval_issue}`
  以及逐决策明细 `per_decision`。无改动历史的英雄计入 “outside any known interval”。
  `use_intervals=False` 可关闭新增统计。

### 2. 两份未接线语料的逐决策调整

`games_hero_b.parquet` **没有 `LEGACY` 列**：过期英雄是把 pick/ban 列表里的 hero_id
替换成哨兵 `0`（`heroes.parquet` 无 id 0；基础语料里也无 0）。因此过期英雄集合由
基础语料与变体的逐局对比精确恢复。`games_soft_b.parquet` 的 `sample_weight`
列来自 `1 - 0.5 * n_stale / 17`。

```python
from research.datasets.validity import resolve_task_adjustments

adj = resolve_task_adjustments(validity, tasks)
# {'hero_masks': ndarray(n_tasks, n_heroes)|None,
#  'sample_weights': ndarray(n_tasks,)|None, 'note': str}
# unfiltered / rework_tier_b / rework_tier_a -> 两者均 None（整局口径，无需逐决策调整）
# hero_mask_tier_b -> mask = legal_mask AND not LEGACY=0/stale
# soft_tier_b     -> sample_weight 直接送进 BC loss
```

`resolve_task_adjustments` 只接受五个策略名；`BenchmarkBundle.validity == "custom_path"`
是 provenance 标签，调用方必须传原始策略名（未指定时为 `rework_tier_b`），不要传
`"custom_path"`。

### 3. 关键发现：task → games 行的映射**不完整**

`DecisionTask`（`src/kplbp/bench/tasks.py`）**没有 `battle_id`**。当前可用键：

- `series_id = row.match_id`，`game_index = row.game_no`（**不是** `row.game_index`）；
- `(match_id, game_no)` 在 6 个历史 match_id 上重复（14 行），无法唯一定位；
- 全部语料中 `game_no != game_index` 的有 24 行，若把 `game_index` 误当
  `row.game_index` 会映射到错误的局。

因此 V3 provider **优先**读 `task.battle_id` 或 `task.meta['battle_id']`（唯一键），
否则回退 `(series_id, game_index) → (match_id, game_no)`；遇到重复键时抛
`NotImplementedError`（消息含缺失字段 `battle_id`），绝不返回全 True 的 mask 或编造权重。
合成任务 / 自定义语料映射到 0 行时抛 `ValueError`。

**给 runner/owner 的具体改动建议**：在 `TaskBuilder.build()` 构造 `DecisionTask` 时
透传 `battle_id=str(row.battle_id)`（新增字段或写入 `meta`），然后把
`resolve_task_adjustments(validity, tasks)` 的结果应用到损失：mask 位置置为
跳过该动作样本（保持占位以维持阶段正确），sample_weight 进入加权交叉熵。
runner 还需把 `audit_version_drift(..., use_intervals=True)` 的返回值写入
`BenchmarkBundle.version_audit`；本子任务不拥有 runner/benchmark，未修改它们。

### 4. 导出与验证

新 API 目前从子模块直接导入（`research.datasets.validity` /
`research.datasets.versioning`）；`research/datasets/__init__.py` 不在本次文件所有权内，
如需 `from research.datasets import ...` 请由 owner 补 re-export。

```powershell
python -m pytest tests/test_research_v3_data.py -q
python -m pytest tests/test_research_validity.py tests/test_research_v2_features.py -q
```
