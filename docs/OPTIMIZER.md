# 选人优化原型（P0 / P1 / P2）

从训练赛工作台搬来的研究原型，代码在 `src/kplbp/optimizer.py`，
静态英雄表在 `src/kplbp/optimizer_data.py`（133 英雄分路 / 19 维能力标签），
命令行入口 `scripts/run_optimizer.py`，回归 `tests/test_optimizer.py`。

数据只用本仓库 `data/processed/games.parquet`，每场生成蓝红两个队-局视角；
训练赛与 KPL 不混算（当前只有 KPL 口径）。

## 模型

- P0：`max Σ c_h x_{h,l}`，每路恰好 1 人、每英雄最多 1 路、禁用排除。
  \(c_h = 0.5\cdot能力标签占比 + 0.5\cdot 收缩胜率优势\)。
- P1：加入 \(s_{ij}y_{ij}\)，\(y=x_i x_j\) 线性化为
  \(y\le x_i,\ y\le x_j,\ y\ge x_i+x_j-1\)；\(y\) 连续，只对 \(x\) 分支。
- P2：对历史高频对手阵容做鲁棒 maximin：\(v\le\) 各场景得分，最大化 \(v\)；
  克制项来自跨阵营对位胜率超出个体基线的信号，场景重叠用惩罚而非全局禁用。

求解器是自带的两阶段单纯形 + 0-1 分支定界，无新增依赖。

## 重要结论：负面结果

P1 的 LP 松弛在训练赛工作台数据上出现分数解（上界 1.9295、整数最优 1.8121），
说明配合项确实需要分支定界。但 P2 的时间外检验（本仓库 `games.parquet`，
按日期 70/30 切分）显示：正克制信号组胜率 49.6%（450 次决策），负信号组
50.7%（458 次），增益 **−1.1pp**，`generalizes=false`。克制关系在本数据上
不泛化，P2 只能作方法学演示，不能用于决策——与本项目「没有可信价值评估，
只有模仿轨道可用」的结论一致。

## 运行

```bat
.venv_llm\Scripts\python.exe scripts/run_optimizer.py --bans 镜 澜
.venv_llm\Scripts\python.exe scripts/run_optimizer.py --synergy --out result.json
.venv_llm\Scripts\python.exe scripts/run_optimizer.py --robust --validate --scenarios 20 --max-counter-pairs 40
.venv_llm\Scripts\python.exe -m pytest tests/test_optimizer.py -q
```

## 追加：与固定 OOS 基线的交叉验证（2026-11-19）

本原型已接入项目固定 OOS 集（8 大场 / 440 个 BO7 pick 决策），
与部署 selector v29np **共用同一 top-8 候选池**、只用仍缺分路，
系数按比赛日 as-of 从 `games.parquet` 历史比赛统计（不引入未来信息）。

| 臂 | Top-3 | Δ vs selector | 95% CI（大场 cluster） |
|---|---:|---:|---|
| selector v29np | 34.32% | — | — |
| P0 线性 | 22.95% | −11.37pp | [−15.10, −7.71] |
| P1 + 配合 | 22.27% | −12.05pp | [−16.04, −8.54] |
| P2 + 克制 + 鲁棒 | 27.27% | −7.05pp | [−10.21, −4.37] |

三臂均显著低于 selector；P2 相对 P0 的回升不足以改变判定。
这与本文原有的 P2 时间外检验（−1.1pp、`generalizes=false`）方向一致，
也与项目「没有可信价值评估，只有模仿轨道可用」的结论一致。
协议 [ilp_baseline_protocol.md](ilp_baseline_protocol.md) §9，
结果 [optimizer_arms_results.md](../reports/optimizer_arms_results.md)，
脚本 `scripts/experiment_optimizer_arms.py`。

### 系数窗口 / 收缩扫描（协议 §10）

检验「系数过期或噪声大」是否是失败原因：同一固定集、同一候选池，只换 P0 胜率系数的
估计窗口与先验强度（严格 as-of）。主对比 W_60（近 60 天）− W_full（全历史）：
**−0.94pp，95% CI [−3.96, +1.46]**（8 大场），无正向证据；
探索性的 W_30 / W_120 / 强收缩 s100 分别为 25.68% / 18.64% / 22.50%，
都仍远低于 selector 34.32%。

机制上：窗口缩短把候选系数标准差从 0.0242 抬到 0.0464，对齐没有上升；
强收缩把标准差压到 0.0218，对齐也没有改善。**「系数尖锐度/噪声」不是主要解释**，
更符合 `search_credible_judge.md` 的「目标错配」结论。
产物：`scripts/experiment_coefficient_windows.py`、
[coefficient_windows_results.md](../reports/coefficient_windows_results.md)。
