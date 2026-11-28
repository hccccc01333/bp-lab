# 方向 2 + 方向 3 结论

> 2026-11-18。项目需求做评估体系升级（方向 3）和 off-policy 反事实（方向 2）。
> 两者都完成了，方向 3 成功，方向 2 证明在当前设定下不可行。

## 方向 3：评估体系升级 ✅ 成功

`scripts/evaluate_selector_calibration.py`，报告 `reports/selector_calibration.json`。

把评估从 Top-k 升级到校准分布（NLL/Brier/ECE/temperature/置信度分层/意图歧义）。

**校准结论**：temperature scaling 几乎无用（ban T=1.10 只降 NLL 0.0009 CI 跨 0；
pick T=1.00 不动）。selector 的 softmax 本来就校准得不错（ECE ban 0.036 / pick 0.076）。

**置信度是真实的**（验证尺子有效）：

| 置信度 | ban 准确率 | pick 准确率 |
|---|---:|---:|
| 低 50% | 17.8% | 18.5% |
| 高 50% | 48.6% | 36.8% |
| 高 90% | 75.2% | 77.3% |

高置信决策准确率是低置信的 4 倍——selector 的概率可以作为行为策略的可靠代理。

**意图歧义**（量化了框架文档 §3.1 的判断）：

```
ban:  拆组合 entropy 1.73 acc 46% | 强度/补位/替代 entropy 2.39 acc 20%
pick: 所有意图 entropy 2.35-2.42 acc 20-26%（无区分）
```

ban 阶段"拆组合/封克制/版本封"是低熵高准确（教练选择集中），"强度/补位/替代"
是高熵低准确（本质多解）。这解释了 Top-1 误差的一部分来自意图歧义而非模型能力。

## 方向 2：off-policy 反事实 ❌ 不可行（两个层面的障碍）

### 障碍 1：单步 IPS 概念错误

`scripts/ope_ips.py`：把每手当独立 contextual bandit，reward 用单局胜负。
结果 ban −0.67pp CI [−4.9,+3.4]、pick +2.05pp CI [−1.1,+5.0]，都跨 0。

但这是**错误的应用**：BP 是 20 手序贯博弈，胜负依赖整条 10-pick 阵容，
改第 k 手会改变后续所有手的状态。单步 importance weighting 不成立。
数字只作记录，不作结论。

### 障碍 2：轨迹级 IPS 权重崩溃（决定性）

`scripts/ope_trajectory_check.py`：正确的 OPE 是轨迹级
`w = ∏_h p(top1_h)/p(coach_h)`，reward 用整局胜负。

| 阶段 | 局数 | 每局手数 | log 权重范围 | ESS | max 单局权重占比 |
|---|---:|---:|---:|---:|---:|
| ban | 165 | 8.8 | [1.3, 17.5] | **1.30/165 (0.8%)** | 87.4% |
| pick | 165 | 8.5 | [2.3, 17.7] | **1.98/165 (1.2%)** | 70.4% |

16–20 手连乘让权重跨度达 e^16，ESS 从 165 崩到 1–2——**单一局贡献了 70–87% 的
估计量**。轨迹级 IPS 在这个样本量下没有统计意义。

### 障碍 3：DR 的 reward model 不可靠

Doubly Robust 需要一个准的 `Q(s,a)`（给定局面和动作的价值）。我们的 draft
value model AUC 0.63（且 sigma 无效），不够格当控制变量——DR 会退化回有偏的
direct method。

### 结论

**OPE 在当前设定下不可行**，三个障碍层层递进：单步错 → 轨迹权重崩 → DR 无可靠
reward model。这不是实现问题，是 **16–20 手连乘 + 165 局 + 弱 outcome 模型**的
结构性限制。要支持 OPE 需要：成千上万局轨迹（×10 以上）、或 per-hand 即时奖励
（而非整局胜负）、或准得多的 reward model——三者都没有且不需要新数据源也造不出。

## 与项目全局的连接

方向 1（意图）→ 负；方向 2（OPE）→ 不可行；方向 3（评估）→ 成功但只改善尺子。
加上此前的价值模型、denial 规则、comfort、反事实平局——**所有"超过教练"的路线
都已从各自角度关闭**。方向 3 是唯一的正收益，但它是测量工具，不是提升手段。

## 产物

```
scripts/evaluate_selector_calibration.py  -> reports/selector_calibration.json
scripts/ope_diagnostics.py                 -> reports/ope_diagnostics.json
scripts/ope_ips.py                          -> reports/ope_ips.json
scripts/ope_trajectory_check.py             -> reports/ope_trajectory_check.json
```
