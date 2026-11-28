# 教练盲评协议（路径 b 的最终交付物）

> 动机：模拟器 A/B 与 comfort 消融已证明——选手维度在单局胜负里没有可测信号
> （reports/series_counterfactual.md），任何"系列感知是否更好"的问题都绕不开
> 人类判断。盲评把判断权交给教练/解说/高水平玩家，且**评委不知道哪个选项来自
> 谁**，避免品牌与来源偏差。

## 工具链

| 文件 | 作用 |
|---|---|
| `scripts/build_blind_eval.py` | 从官方比赛 JSON 采样决策点，生成匿名盲评 HTML + 独立答案卷 |
| `reports/blind_eval_*.html` | 盲评卷（浏览器打开，点选 + 导出 JSON） |
| `reports/blind_eval_*_key.json` | 答案卷（哪个选项是教练、哪些来自 selector——评分前不要看） |
| `scripts/score_blind_eval.py` | 读评委导出的 JSON，输出指标 |

## 流程

1. **生成**（默认 40 题、每场最多 6 题、11 月比赛）：
   ```bash
   python scripts/build_blind_eval.py \
     --history "<DATA_ROOT>/data/history" \
     --n-decisions 40 --out-prefix reports/blind_eval_nov
   ```
2. **盲评**：评委在浏览器里对每个局面选"你认为最优的一手"。每个卡片的选项 =
   部署版 selector Top-3 ∪ 教练实际动作（去重、随机排序、无标注）。
3. **打分**：
   ```bash
   python scripts/score_blind_eval.py --key reports/blind_eval_nov_key.json \
     --answers blind_eval_answers.json
   ```
   核心指标 `judge_matches_coach_all`：评委的最优选择与教练实际动作一致的比例。
   参考基准：随机（1/选项数）≈ 27%；若评委命中教练显著高于随机，而评委与
   selector 的重合率也高，说明 selector 的建议进入了"人类认为的正确集合"。

## 解读框架

- `judge→coach` 命中率高 + 评委与 selector 重合高 → AI 建议与教练/专家判断
  不可区分，"达到可用"的人类证据；
- `judge→coach` 高但评委很少选 selector → AI 与专家判断系统性分歧，逐题
  复盘分歧点（答案卷里有每题的 coach/selector 归属）；
- `judge→coach` 低 → 该批局面的教练动作本身高熵（和 Top-1 30.3% 的老结论
  一致），盲评改成多评委取多数后再看。

## 与已有证据的关系

wuce 盲测（reports/wuce_pilot_20261110.md）是与外部 AI 对比；本工具是与
**人类评委**对比，且选项混入教练真实动作，测的是"AI 建议是否进入了
专家认为的正确集合"，是路径 (b) 在无模拟器、无私有数据条件下最后的
独立评估手段。
