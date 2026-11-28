# 实验 A 预注册协议：Draft Value 可信度检验（是否启动搜索的闸门）

> 2026-11-19。**规则先写死，再看结果**。本文是 `scripts/experiment_value_credibility.py`
> 的预注册协议，目的是回答一个前置问题：在启动任何 MCTS/PUCT 搜索之前，
> 我们有没有一把能区分“好阵容”和“坏阵容”的尺子。
>
> 背景：[docs/eval_ope_conclusion.md](eval_ope_conclusion.md) 已证明轨迹级 OPE 在
> 165 局 / 16–20 手连乘下 ESS 崩到 1–2；DR 又依赖一个不存在的可信 `Q(s,a)`。
> [docs/v12_draft_value.md](v12_draft_value.md) 指出唯一可用的替代尺子是
> 局内 V12 的早期优势 `p8`，并给出两阶段分解
> `logit p8 = f(队伍强度) + g(阵容) + ε`；其中 `g` 的偏相关只有 +0.013，
> 但验证集仅 209 局，只能记为“未观察到”，不能记为“已证明为零”。
> 本协议把该检验固化为可复现的固定验证集 + 预先注册的停止规则。

---

## 1. 研究问题与边界

**问题**：控制赛前队伍强度 `f` 之后，阵容表示 `g` 能否解释 `p8` 的残差？

**边界（写死，不允许事后修改）**：

1. `p8` 是 V12 局内模型在第 8 分钟输出的早期优势概率，是**代理目标收益**，
   不是真实比赛胜率，也不是反事实胜负。即使通过，也只能说“代理收益排序可信”。
2. 本检验**不**评估 selector 的 Top-k，也不评估 OPE。`g` 的输入是完整 10 人阵容
   （赛后可见的终态），不是 BP 前缀；通过本闸门只是在逻辑上允许进入实验 B，
   不等于搜索一定有效。
3. 数据固定在 2026-06-17 ~ 2026-10-16 的 archive 窗口，不摄入 11 月 forward 归档。

---

## 2. 固定验证集规格

脚本：`scripts/build_v12_draft_curves.py` → `data/processed/v12_draft_curves.parquet`

1. 读 `data/realtime/site_live_history.json`（289 条），按 `battle_id` 与
   `prematch_games_raw.jsonl` 对齐；`battle_id` / `match_id` 必须按字符串读取。
2. 时间窗：`2026-06-17` ≤ live `date` ≤ `2026-10-16`（与 V12 模型重叠期）。
3. `p8` / `p12` / `p16` 定义：`pts` 中**第一个** `t >= 8 / 12 / 16` 的快照的
   `p_camp1`；不做插值。若没有对应快照，该局该标签为空。
4. 阵容口径统一为 **camp 视角**（与 `p_camp1` 一致）：
   - `camp1_is_team1 = True` → blue = `picks1`, red = `picks2`, `y_camp1 = y`
   - 否则 → blue = `picks2`, red = `picks1`, `y_camp1 = 1 - y`
   - live 的 `win`（1/2 = 赢家阵营）必须与 `y_camp1` 一致，否则丢弃该局。
5. 赛前强度 `f`：取外部项目 `reports/prematch_walkforward_v2_predictions.csv`
   的**样本外** `p_v1_lr`（V1 base LR，2026 test AUC 0.723；训练截止早于本窗口）。
   `camp1_is_team1=True` 时 `f = p_v1_lr`，否则 `f = 1 - p_v1_lr`。
   缺失该 match 的局丢弃。
6. 剔除：picks 不足 5 人、英雄 id 不在 `heroes.parquet`、p8 缺失、f 缺失、
   `win` 与 `y_camp1` 冲突。
7. 分组单位：`match_id`（一个大场/系列赛）。所有 bootstrap 与交叉验证按大场聚类。

验证集是**评估集**，不是训练集：`f` 来自样本外预测，`g` 在验证集内部做
K 折 OOF（不跨大场泄漏）。任何在 2026-06 之后训练的模型都不得进入本协议。

---

## 3. 预先指定的模型

记 `z = logit(clip(p8, 0.01, 0.99))`，`F = logit(f)`。

**基线**：`z ~ β0 + β1·F`（最小二乘），残差 `r = z - ẑ_base`。

**`g` 候选（只检验这三个，不允许事后增删）**：

| 名称 | 表示 | 维度 | 训练方式 |
|---|---|---:|---|
| `g_hero` | 蓝方 one-hot − 红方 one-hot（133 英雄） | 133 | Ridge，C 由训练折内 5 折网格选择 {1, 10, 100, 1000} |
| `g_struct` | 双方能力 8 维 + 分路计数 5 维 + 缺口/覆盖 2 维的差值 | 15 | Ridge，固定 α=10（低维，无需重网格） |
| `g_meta` | 91m 逐日 meta 强度均值差 + phase_prior 两维差 | 3 | Ridge，固定 α=10（对照项） |

- `g_hero` 是**主问题**：英雄级阵容交互是否携带超出赛前强度的早期优势信号。
- `g_struct` 与 `g_meta` 是次要问题：结构化先验能否替代英雄级学习。
- 所有 `g` 用 5 折 OOF（按 `match_id` 分组，GroupKFold），在残差 `r` 上拟合。

**指标（全部在 OOF 上计算）**：

1. `ΔR² = 1 − SSE(F+g) / SSE(F)` —— 主指标。
2. `partial_r = corr(g_oof, r)` —— 可解释性辅助。
3. `cluster_ci`：按 `match_id` 聚类 bootstrap 5,000 次，报告 `ΔR²` 的 95% CI。
4. `fold_sign`：5 折中 `ΔR² > 0` 的折数。
5. `shuffle_ci`：把 `r` 在大场间随机置换 500 次重跑 OOF，得到 `ΔR²` 的零分布；
   报告 95 分位数。

---

## 4. 停止规则（GO / NO-GO）

**GO（允许启动实验 B）**：至少一个 `g` 同时满足以下四条：

1. `ΔR² > 0.02`；
2. `partial_r > 0.15`；
3. `cluster_ci` 下界 > 0；
4. `shuffle_ci` 的 95 分位数 < 该 `g` 的实际 `ΔR²`；
5. 且 `fold_sign >= 4`。

**NO-GO**：没有任何 `g` 满足全部条件。此时：

- 不启动 B、C，不扩算力做搜索；
- 结论写为“当前 209 局固定集上未观察到可用的代理价值排序”，
  与 [docs/v12_draft_value.md](v12_draft_value.md) §5 的口径一致：
  **未观察到 ≠ 证明为零**；
- 后续路线收敛为两条：扩大有 minute 快照的样本（每日 live capture，目标
  500–1000 局）与人类教练盲评（[docs/coach_blind_eval.md](coach_blind_eval.md)）。

即使 GO，也只允许 B 使用 `代理目标收益` 这个表述；任何“胜率提升”宣称都需要
独立专家评价、反事实实验或真实训练赛反馈。

---

## 5. 多重检验与限制

1. 三个 `g` 是预设的次要/主问题，不做跨 `g` 的 Bonferroni 调整；但 GO 要求
   全部四个门槛同时通过，且必须报告三个 `g` 的完整结果，不允许只报最好的一个。
2. n≈209、系列数≈60，ΔR² 的标准误会很大；`shuffle_ci` 是必要的防自杀控制。
3. `p8` 是赛后执行结果，含选手执行与对手适应，不是纯阵容因果效应。
4. 本协议回答的是“尺子是否可信”，不是“搜索是否能超过教练”。B 的结果仍需
   独立盲评或真实训练赛验证。

---

## 6. 复现（脚本实现后执行）

```bash
python -I scripts/build_v12_draft_curves.py
python -I scripts/experiment_value_credibility.py
```

产物：

```
data/processed/v12_draft_curves.parquet   # 固定验证集（gitignored，可重建）
reports/value_credibility_a.json          # 逐指标明细
reports/value_credibility_a.md            # 报告 + GO/NO-GO 自动判定
```

---

## 7. 执行记录（2026-11-19）

实际固定集为 **188 局 / 56 个大场**（窗口内 189 局，1 局无 p8 快照被剔除），
比 [docs/v12_draft_value.md](v12_draft_value.md) 的 209 局少 21 局——差异来自
本协议额外要求样本外赛前 LR 预测存在且 `win` 与 `y_camp1` 一致。集合规格
以 `reports/v12_draft_curves.json` 为准。

主结果：**NO-GO**，三个 `g` 全部未过门槛，详见
[reports/value_credibility_a.md](../reports/value_credibility_a.md)。

补充诊断（功效模拟、标签/基线敏感性、同大场价值排序一致率、样本量外推）
在 `scripts/experiment_value_credibility_diagnostics.py`，报告
[reports/value_credibility_a_diagnostics.md](../reports/value_credibility_a_diagnostics.md)。
**诊断是探索性的，不重新开启闸门，也不改变 GO/NO-GO 判定。**
