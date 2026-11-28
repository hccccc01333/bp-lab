# 预注册协议：面向动态赛事的 BP 领域泛化——Group DRO / CVaR / ERM 对比（2026-11-20）

> 状态：**预注册完成，尚未运行实验**。所有问题、切分、臂、超参、指标和判定规则在运行前写定。
> 本实验对应「跨赛事分布鲁棒 BP 决策学习」（Cross-Tournament Distributionally Robust BP
> Decision Learning, CT-DRO）的第一轮。
> 实现：`scripts/experiment_group_dro.py`；结果（运行后生成）：`reports/group_dro_results.{json,md}`。

---

## 1. 问题与边界

**研究问题**：只用专家动作标签（不需要胜负价值），在严格时间外切分下，
面向「组」（赛事）的鲁棒优化目标能否改善最差赛事的模仿精度，而不显著损害总体模仿精度？

- 指标含义：Top-1 / Top-3 = 教练实际动作是否进入模型排序前 1 / 前 3。
  **这是「像不像教练动作」，不是胜率、不是策略强度、不是 UTILITY 提升。**
- 不触碰部署：`draft_server.py` / selector checkpoint 均不改动。
- 不使用胜负标签、阵容价值、复盘价值或任何代理胜负信号训练；
  只使用 `games.parquet` 中回放出的专家 ban/pick 动作。
- 本轮**不验证** CFR / PSRO / GFlowNet 等需要可信效用的方向。

## 2. 数据与回放

- 源：`data/processed/games.parquet`，过滤 `ban_count == 5` 且 `date >= 2024-10-01`。
- 赛事白名单：沿用 `scripts/experiment_loto_selector.py:89-98` 的 8 个五 Ban 赛事
  （25 春 / 25 夏 / 25 年总 / 25 冬冠 / 26 春 / 26 挑战者杯 / 26 夏 / 26 年总）。
  其余赛事样本量过小，不纳入本轮。
- 英雄表：固定使用 `data/models/feature_spec_full.json` 的 124 英雄 id（所有折、所有臂共用）。
  表的统计特征（meta_pick / meta_ban / roles）由**该折的训练子集**构建，val/test 不参与。
- 样本：复用 `scripts/train_bc_kpl.py` 的 `extract()`（真实 KPL 20 步序列 + 全局 BP 约束），
  每步一个决策；非法回放整条系列赛丢弃。
- 组标签：`league_id`，由 `match_id → league_id` 映射外挂到每个决策
  （与 `experiment_loto_selector.py:322-325` 同口径，禁止按日期区间猜测）。

## 3. 时间外切分协议（两套，均为预注册）

### 3.1 主协议 R：滚动起点 + 累积测试（rolling-origin cumulative）

起点 `C ∈ {2025-09-01, 2026-01-01, 2026-04-01, 2026-06-01, 2026-08-01}`：

- `train` = 白名单赛事中 `date < C` 的所有局；
- `test` = 白名单赛事中 `date >= C` 的所有局（直到数据末尾 2026-11-01）；
- `val` = train 中按日期排序后最后 10% 的**系列赛**（整场切分，seed 42 仅用于可复现 tie-break），
  保证 val 严格早于所有 test。
- 同一 `match_id` 的 20 步必须同属一个 split。
- 每个 C 的 test 至少含 2 个组且每组 ≥200 决策；不满足则跳过并在报告中注明（不得事后改 C）。

### 3.2 副协议 F：按赛事前向链（forward-chain）

沿用 `experiment_loto_selector.py:505-511`：

- 白名单赛事按开始时间排序 `T0..T7`；
- 对 `j = 2..7`：`train = T0..T(j-2)`，`val = T(j-1)`，`test = Tj`。
- 这是更严格的赛事级时间外推，但每个 test 只有 1 个组，因此只用总体 Top-3 统计。

### 3.3 防泄漏

- 英雄表统计、频率基线只用 train；`max_patch` 类版本特征本轮不使用。
- val 只用于早停（固定口径，见 §5），test 只用于一次最终评测。
- 所有臂在同一折共享完全相同的 train/val/test 决策集合与英雄表。

## 4. 臂（唯一变量是训练目标）

所有臂使用同一个 `DraftPolicy`（`use_prior=False`，`d_hero=16`，`d_hidden=64`，`n_layers=2`，`dropout=0.1`），
同一个 AdamW、lr=1e-3、weight_decay=1e-4、batch=128、梯度裁剪 5.0、seed=42、step 预算 2500、
每 100 step 验证一次、patience 400 step、按 val 平均 CE 早停。

记 per-sample CE 为 `ℓ_i`，组 g 的组内均值损失为 `L_g`：

| 臂 | 目标 | 固定超参 |
|---|---|---|
| **ERM** | `mean_i ℓ_i` | — |
| **GroupDRO** | `Σ_g q_g L_g`；每 batch 后 `q_g ← q_g · exp(η · L_g.detach())` 并归一化；`q` 初值 uniform；只更新 batch 中出现的组 | `η = 0.05` |
| **CVaR** | batch 内最差 `ceil(α·B)` 个样本 CE 的均值 | `α = 0.10` |
| **GroupBalance** | 各组均值损失等权平均（`Σ_g L_g / G`，即静态逆频率权重） | — |

- `η=0.05`、`α=0.10` 为运行前写定；`η∈{0.01, 0.10}`、`α∈{0.05, 0.20}` 只作为探索性敏感性，不参与主判定。
- `GroupBalance` 用于区分「只是组间再平衡」与「自适应鲁棒优化」两种机制。
- 不加入时间衰减臂：既有 `reports/league_cutoff.md` 已单独研究过，本轮聚焦 DRO 机制。

## 5. 早停与模型选择

- 每 100 step 在 val 上计算**平均 CE**（所有臂统一口径，与训练目标解耦）；
- 取 val 平均 CE 最低的 checkpoint；连续 400 step 无改善则停止；
- 每个折、每个臂保存 `policy.pt` 与训练曲线（group 权重轨迹、train/val loss）。

## 6. 指标与统计

- 单组指标：用 `scripts/train_bc_kpl.py:rank_metrics` 在完整英雄空间上计算 `top1 / top3 / log_loss / mrr`。
- 每折每臂报告：
  1. `overall_top3`：test 全量样本加权 Top-3（即「总体一致率」）；
  2. `groups[g].top3`：每个 test 赛事的 Top-3；
  3. `worst_group_top3` = `min_g groups[g].top3`（仅 R 协议，且组样本数 ≥200）；
  4. `mean_group_top3` = 组等权平均（仅 R 协议）；
  5. `min_overall_top3_regression`：总体 Top-3 相对 ERM 的差值。
- 配对显著性：每个 active 臂 − ERM 得到**折级差值向量**，用
  `scripts/experiment_loto_selector.py:cluster_boot_delta` 做 5000 次 cluster bootstrap（seed 0）。
  R 协议按 cutoff 聚类（5 折），F 协议按赛事聚类（6 折）。**不是决策级 bootstrap**。

## 7. 判定规则（运行前写定，不得事后放宽）

主对比 = **GroupDRO − ERM**，主指标 = R 协议的 `worst_group_top3`：

- **正向证据**：折级差值 ≥4/5 为正 **且** cluster bootstrap 95% CI 下界 > 0；
- **负向 / 无证据**：其他情况。此时表述为「当前数据下未观察到 Group DRO 的最差赛事增益」，
  **不得**表述为「DRO 无效」或「Group DRO 不适用」。
- **护栏**：若 GroupDRO 的 `overall_top3` − ERM 的 95% CI 下界 < −0.01（下降超过 1pp），
  即使主指标为正，也标记为 `guarded_negative`，不得推荐部署。
- CVaR / GroupBalance 为次要臂，只报告点与 CI，不设独立门槛；
  任一臂的正向结论同样受护栏约束。
- 若 R 协议的 test 组数不足导致有效折 < 3，本轮判定为 `inconclusive`，不得外推结论。

## 8. 敏感性（探索性，不参与主判定）

- GroupDRO 的 η ∈ {0.01, 0.10}；CVaR 的 α ∈ {0.05, 0.20}；
  仅在 R 协议的单个固定 cutoff（2026-06-01）上跑，用于确认主超参不处于悬崖。

## 9. 复现命令

```bash
# 主协议 R + 副协议 F，1 seed
.venv_llm\Scripts\python.exe -I scripts/experiment_group_dro.py --protocol both --seeds 42 \
  --steps 2500 --report reports/group_dro_results.json

# 从已有 JSON 重新渲染报告（不重跑训练）
.venv_llm\Scripts\python.exe -I scripts/report_group_dro.py reports/group_dro_results.json
```

## 10. 已知局限

1. 模仿精度不等于胜率；本实验不能回答「更强」。
2. 组标签只按赛事；版本阶段 / BO 赛制交叉组留待后续，避免在同一轮里增加多重比较。
3. 单 seed 初筛；若出现正向证据，必须补 42/43 双 seed 复核后才允许写正面结论。
4. `DraftPolicy` 是集合式浅模型，与部署的 selector（序列 + 宽候选池）不同架构；
   结果只对该研究骨架成立，不能替代 selector 上的复现。
5. R 协议的 test 是累积窗口，早期 cutoff 的 test 跨越多个版本，混合了「赛事差异」与「版本漂移」，
   两者在本轮不可分离。
6. （运行后补充观察，不改判定规则）按日期切分会让 25 夏 / 25 冬冠 / 26 春 / 26 夏在部分 cutoff
   同时出现在 train 与 test（**系列赛仍完全不重叠**）。因此 `worst_group_top3` 的「组」应理解为
   「时间外测试窗口内的赛事分段」，而非「完全未见过的赛事」。完全未见赛事的外推由副协议 F 覆盖。
