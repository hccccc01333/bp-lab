# 教练盲评预注册（2026-11-19，评分前写死）

> 依据 `docs/coach_blind_eval.md` 的工具链。卷子 `reports/blind_eval_nov.html`
> 已生成（40 题、11 月比赛），答案卷 `reports/blind_eval_nov_key.json` 评分前不得查看。
> 评委为项目内 KPL BP 领域专家，单评委；每题选项 =
> 部署版 selector Top-3 ∪ 教练实际动作，去重随机排序，无来源标注。

## 1. 主问题

**AI 建议是否进入了专家认为的「正确集合」？**
不是「AI 能否战胜教练」，也不是胜率评估。

## 2. 指标

1. `judge_matches_coach`：评委选中的选项 = 教练实际动作的比例（主指标）。
2. `random_baseline`：逐题 `1/选项数` 的均值（~0.27–0.30，随去重变化）。
3. `judge_in_selector_top3`：评委选中的英雄属于 selector Top-3 的比例。
4. `judge_is_selector_top1`：评委选中的英雄 = selector Top-1 的比例。
5. 按 ban / pick 分开报告。

主指标 95% Wilson CI；对随机基线做精确二项检验（单侧）。

## 3. 判据（互斥，评分前锁定）

- 有效样本：已作答 ≥30 题。低于 30 题只报描述统计，不下结论。
- **阳性（AI 建议进入专家正确集合）**：`judge_matches_coach` 的 95% CI 下界
  > `random_baseline`，且 `judge_in_selector_top3` ≥ 0.70。
- **系统性分歧**：上述第一条件成立但 `judge_in_selector_top3` < 0.70
  → 专家认同教练、但不认同 selector；逐题复盘分歧点。
- **无证据**：主指标 CI 包含随机基线 → 该批局面教练动作高熵或评委与教练不一致，
  不宣称任何 AI/教练一致性结论；这与 Top-1 30% 的老结论相容。
- 不因结果调整阈值、不重抽题、不看答案卷后再「复核」个别题。

## 4. 边界

- 单评委、40 题：CI 会较宽，阴性不等于「AI 差」，阳性也不等于「胜率提升」。
- 题目来自 11 月比赛；与 10 月留出不是同一批数据。
- 弱标签/解释路由的循环性问题不在此评测量之内；本评量只测人类选择一致性。

## 5. 流程

1. 打开 `reports/blind_eval_nov.html`，逐题选「你认为最优的一手」。
2. 点「导出答案 JSON」，得到 `blind_eval_answers.json`，告诉我文件路径。
3. 运行 `python -I scripts/score_blind_eval.py --key reports/blind_eval_nov_key.json --answers <路径>`，
   按上述判据写报告并更新文档。
