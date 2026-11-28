# 预注册协议：把可信裁判当尺子，量化「目标错配」（2026-11-20）

> 状态：**分析前写定，未事后改判据**。复用已有机器结果
> `reports/search_credible_judge.json`（599 个 2026-10 决策状态，每行含 base/wr/vm
> 三套候选分数、教练实际动作的候选内排名、judge 分）。**不重跑搜索、不重训模型。**

## 1. 问题

ILP / P0-P2 / 系数窗口四轮都没有教练对齐增益，机制解释是「裁判（短时程群体胜率）
与教练目标（体系补完 / 克制 / 跨局资源）错配」。本协议把这个解释变成可复核数字：

> 当 selector 已经选中教练动作时，可信裁判是否仍系统性地更偏好另一个分数更高的英雄？

若是，则「优化裁判分」必然偏离教练，与求解器和系数质量无关。

## 2. 数据与使用范围

- 只取 `in_cand=True` 且 `actual_wr` 非 None 的行（教练动作在候选集内、裁判分可得）。
- `base_*` = selector 顺序；`wr_*` = D-1 可信裁判；`actual_*` = 教练实际动作。
- 每行按 `match_id` 聚类做 bootstrap（2000 次），报告 95% CI。

## 3. 指标（全部为描述性，不是胜率）

| 指标 | 定义 |
|---|---|
| `judge_top1_agreement` | mean(wr_rank == 1) |
| `selector_top1_agreement` | mean(base_rank == 1) |
| `judge_prefers_over_coach` | mean(wr_wr > actual_wr)：裁判给别人的分高于教练动作 |
| `mean_judge_gain` | mean(wr_wr − actual_wr)：裁判相对教练动作的平均净偏好 |
| `disagree_when_coach_right` | 在 base_rank==1 的行中，wr_choice != base_choice 的比例 |
| `mean_gain_when_coach_right` | 在 base_rank==1 的行中，mean(wr_wr − base_wr) |
| `corr_gain_vs_coach_right` | point-biserial：每行 (wr_wr − base_wr) 与 1[base_rank==1] 的相关 |

## 4. 判定规则（互斥，事前锁定）

- **支持目标错配**：`disagree_when_coach_right > 0.50` 且 `mean_gain_when_coach_right > 0`
  且其 cluster bootstrap CI 下界 > 0；同时 `corr_gain_vs_coach_right < 0`。
- **未支持**：任一条件不满足 → 只报告描述数字，不宣称机制确证。
- 这些数字只说明裁判偏好与教练动作的关系，**不证明裁判分低=胜率低**，也不改部署。

## 5. 边界

- 裁判是短时程群体胜率模型（AUC 0.809 真实阵容），不等于教练效用。
- 599 个状态来自 2026-10，单一赛事；候选集只有 5 个，排名粒度粗。
- 教练动作在候选内才进主分析，存在选择偏差，报告覆盖率。

## 6. 产物

`scripts/experiment_judge_as_ruler.py`、
`reports/judge_as_ruler_results.md` / `.json`。

```bash
python -I scripts/experiment_judge_as_ruler.py
```
