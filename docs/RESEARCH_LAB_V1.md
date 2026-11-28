# BP Research Lab V1 — 架构与协议

> 项目仍叫 **kpl-bp-rl**（Python 包 `kplbp`）。本文描述的是在原系统之上新增的研究空间，
> 不是改名，也不是替换现有部署模型。研究空间只读复用 `src/kplbp`，所有产出写入
> `research/` 与 `reports/research_lab/`。

## 1. 三个核心系统

| 系统 | 位置 | 职责 |
| --- | --- | --- |
| Algorithm Zoo（算法库） | `research/methods/`、`research/baselines/` | 容纳统计、推荐、深度、图、搜索、RL、LLM 等算法；按**任务**分接口，不强行统一 |
| BP Benchmark（统一评测） | `research/benchmarks/`、`research/evaluation/` | 固定任务、时间切分、规则集、候选池口径、指标与聚类不确定性 |
| Experiment Lab（实验管理） | `research/experiments/`、`research/findings/`、`research/reports/`、`research/cli.py` | 注册、预检、执行、判定、归档、对比、排行榜、研究发现库 |

辅助空间：`research/datasets/`（数据集版本与快照说明）、`research/environments/`（规则集声明）、
`research/representations/`（共享特征构造，位于 `research/methods/base.py`）。

## 2. 任务接口（为什么要分三种）

```python
class BPPolicy:            # 预测教练下一手
    def fit(self, train_data, val_data=None): ...
    def predict(self, bp_state) -> Prediction: ...
    def save(self, path): ...
    def load(self, path): ...

class OutcomePredictor:    # 预测系列赛胜负 —— 另一套接口
    def fit(self, train_data, val_data=None): ...
    def predict_proba(self, lineup_state) -> float: ...

class SearchPolicy:        # 多步搜索 / 博弈 —— 再一套接口
    def fit(self, train_data, val_data=None): ...
    def search(self, state, budget=100) -> SearchResult: ...
```

`Prediction` 同时携带：合法候选英雄 ID、分数、排序、推理耗时、候选池策略。
统一的是**输入输出契约**，不是把胜负预测伪装成下一手预测。接口定义在
`research/core/interfaces.py`。

## 3. Benchmark 协议（V1）

- 数据集版本 `bp_dataset_v1`，切分版本 `forward_v1`。
- **数据有效性门禁（默认开启）**：`validity = rework_tier_b`，语料为
  `data/processed/hero_reworks/games_valid_tier_b.parquet`。英雄重做使历史决策失效；
  严格档删除 7,407/9,857 局（保留 2,450 局：2,246 train / 39 val / 165 test）。
  `unfiltered` 与 `rework_tier_a` 仅作为敏感性对照，必须显式指定。
  `hero_mask_tier_b` / `soft_tier_b` 有数据文件但 V1 runner 尚不支持逐英雄 mask /
  样本权重，显式拒绝。所有实验记录写入 `validity`、`n_games_dropped` 与
  `validity_audit`。
- 时间切分：`train = date < 2026-09-01`，`val = 2026-09-01..10-01`，`test = 2026-10-01..11-01`，
  `forward = 2026-11`（来自 `games_with_nov.parquet`，保留给最终盲测）。
- 规则集隔离：`kpl_global_bp`（跨局 Fearless + 第七局盲选）、`training_room_bp`、`ranked_bp`。
  V1 只能从现有语料构建 `kpl_global_bp`，其他规则集显式拒绝，不允许混合样本。
- as-of 纪律：91m 风格快照至少滞后 2 天；`leakage_audit` 检查快照滞后、标签合法性、
  重复 ID、切分日期重叠，并检查 test 分的过期英雄比例（清洗后应为 0）。
- **已知局限（V1）**：`heroes.parquet` 的 pick/ban 率覆盖全历史，因此 V1 所有
  方法共享一个 as-of 泄漏；绝对数值偏乐观。**V2 已修复**：用
  `--meta-rate-mode lagged` 按决策日期重建滞后 ≥2 天的 meta 率，并逐决策记录
  snapshot 日期与版本漂移审计。详见
  [RESEARCH_LAB_V2_ASOF_REPORT.md](RESEARCH_LAB_V2_ASOF_REPORT.md)。
- **候选池口径**：所有 V1 基线默认 `full_legal_pool`。历史部署选择器使用 Top-15 union
  候选池；任何受限候选池必须同时报告 `candidate_coverage` 与完整池 Top-3，
  否则数字不可比。
- **独立单位**：一场 BO7 内的逐手决策不独立。配对差异使用 `series_id` 聚类的
  bootstrap 与符号检验；少于 8 个聚类时判定为 `insufficient_evidence`。
- 指标：Top-1 / Top-3 / Top-5、NLL、Brier、ECE、合法性违规、推理耗时，
  以及分阶段 / 分赛事分层结果。

## 4. 实验生命周期与判定

注册 → 预检 → 训练（统一算力预算、固定种子）→ 统一评测 → 判定 → 归档。

判定规则（`research/experiments/runner.py`）：

| 判定 | 条件 |
| --- | --- |
| `supports_improvement` | 配对差异 CI 不跨 0 且方向为正，聚类数充足 |
| `no_gain` | CI 跨 0 且样本足够，未见稳定收益 |
| `insufficient_evidence` | 聚类数不足 / CI 过宽 / 结果对种子敏感 |
| `invalid` | 预检失败、泄漏审计失败、算法抛错 |
| `pending_reproduction` | 基线未接线、历史结果口径不同、需要新比赛复验 |

每条实验归档 5 个文件：`config.yaml`、`metrics.json`、`predictions.parquet`、
`model_metadata.json`、`comparison.md`。排行榜的数据与结果分列显示；
未运行模型显示 `—`，绝不填 0。

## 5. A01–A06（首批同条件对比）

| ID | 实验 | 研究目的 | 状态 |
| --- | --- | --- | --- |
| A01 | Frequency / Markov | 简单历史模型的性能下限 | 已跑（Top-3 0.1250） |
| A02 | LightGBM Ranking | 传统特征模型能否竞争 | 已跑（0.2437，唯一正向证据） |
| A03 | Hero Embedding + Linear | 复现 Draft Atlas 式思路 | 已跑（0.1313，无稳定收益） |
| A04 | Two-Tower | 局面 × 英雄双塔表示 | 已跑（0.0938，无稳定收益） |
| A05 | Transformer | 顺序建模是否改善逐手预测 | 已跑（0.0750，无稳定收益） |
| A06 | v29np | 现有部署模型对照组 | 无法忠实接线 → `pending_reproduction` |

以上为 `--sample 160` 的管线级烟测规模，详见
[RESEARCH_LAB_V1_RESULTS.md](RESEARCH_LAB_V1_RESULTS.md)。

首批验收标准**不是**“有新模型超过 v29np”，而是：每个实验可复现、评价口径一致、
优劣有证据、失败有记录。A06 的接线可行性见
[RESEARCH_LAB_V1_V29NP.md](RESEARCH_LAB_V1_V29NP.md)。

## 6. 研究发现库

`research/findings/` 用 JSONL 记录负结果与适用边界：标题、任务、状态、证据实验、
结果、适用范围、重新开启条件。支持用新算法想法检索历史相近实验，避免重复踩坑。
种子条目来自本项目已有结论（能力特征、OPE/value、845 手历史盲测口径、系列赛聚类、
91m 快照滞后）。

## 7. 运行方式

```bash
# 快速烟测（合成数据，不代表科学结论）
python -m research.cli run --ids A01 A02 --synthetic --sample 120
python -m research.cli compare --ids A01 A02
python -m research.cli leaderboard

# 真实数据（test = 2026-10）
python -m research.cli run --ids A01 A02 A03 A04 A05 A06
python -m research.cli findings --query "能力特征"
```

## 8. V1 不声称什么

- 不声称任何新算法已经超过部署模型；排行榜数字只在同协议、同候选池口径下比较。
- 不把 2026-11 的 845 手结果当作新模型的盲测；它只能作为历史诊断证据。
  该结果的 selector 训练语料来自重做过滤之前，训练有效性也无法从 checkpoint 元数据证明，
  因此 A06 只能标记为 `pending_reproduction`（见 V29NP 可行性报告）。
- 不宣称数据已“彻底干净”：tier_b 只是基于改动公告关键词的启发式严格档，
  版本漂移与 as-of 元特征泄漏仍需 V2 处理。
- 不把代理奖励 / 代理价值模型的机制测试当作真实对局收益。
- 合成数据只用于管线自检，绝不写入科学结论。
