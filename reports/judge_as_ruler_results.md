# 裁判当尺子：目标错配的机器证据

> 协议：[judge_as_ruler_protocol.md](../docs/judge_as_ruler_protocol.md)（分析前写定）。复用 `reports/search_credible_judge.json`，不重跑搜索/训练。有效行 278/599（覆盖 46.4%），40 个大场。

| 指标 | 值 | 95% CI（大场 cluster bootstrap） |
|---|---:|---|
| judge_top1_agreement | 0.2194 | [0.1745, 0.2664] |
| selector_top1_agreement | 0.4928 | [0.4452, 0.5401] |
| judge_prefers_over_coach | 0.7482 | [0.7014, 0.7930] |
| mean_judge_gain_all | 0.1776 | [0.1483, 0.2096] |
| disagree_when_coach_right | 0.7591 | [0.6885, 0.8254] |
| mean_gain_when_coach_right | 0.1907 | [0.1454, 0.2419] |
| corr_gain_vs_coach_right | 0.1586 | — |

- 裁判 Top-1 与教练一致 21.9%，selector Top-1 49.3%。
- 在 selector 已经选中教练动作的 137 个决策里，裁判仍有 75.9% 的情况选择不同英雄，且给替代英雄的分平均高 +0.1907，CI [+0.1454, +0.2419]。
- gain 与「selector 选中教练」的相关 = 0.1586（协议事前预测为负）。
- **判定：not_supported**。事前三项判据：disagree_when_coach_right_gt_0.5=✓、mean_gain_when_coach_right_gt_0_and_ci_gt_0=✓、corr_lt_0_as_preregistered=✗。

> 重要：两项主判据（裁判在 selector 选中教练时仍偏向别人 75.9%、平均增益 +0.1907 且 CI>0）强支持目标错配；但预注册要求的相关系数为负，实测为 **+0.1586**。按事前规则**不翻案**。正号在机制上反而可解释：selector 越像教练，裁判想覆盖它的增益越大。这属于「假设符号预测错了」，不能拿同一次数据改判；若要把修正后的符号写成结论，需新预注册+新数据。

## 边界

- 裁判是短时程群体胜率模型，不等于教练效用；数字只说明偏好冲突，不证明谁胜率更高。
- 教练动作必须在 5 人候选集内才进主分析，存在选择偏差；候选集粒度粗。
- 2026-10 单一赛事、599 状态；不改部署、不改任何模型。

## 复现

```bash
python -I scripts/experiment_judge_as_ruler.py
```