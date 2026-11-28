# 预注册协议：在部署 selector 架构上复核 GroupBalance（2026-11-20）

> 状态：**预注册完成，尚未运行实验**。所有问题、切分、臂、超参、指标与判定规则均在运行前写定。
> 这是「跨赛事分布鲁棒 BP 决策学习」（CT-DRO）第二轮：把第一轮
> [docs/group_dro_protocol.md](group_dro_protocol.md) 在
> `DraftPolicy` 上得到的「静态赛事逆频率再平衡改善最差赛事段」结论，
> 平移到**部署同架构**的 selector 上复核，不改部署。
> 实现：`scripts/experiment_selector_group_balance.py`；
> 结果（运行后生成）：`reports/selector_group_balance_results.{json,md}`。

---

## 1. 问题与边界

**研究问题**：在部署 selector（候选池 listwise + 分相位模型）上，
赛事级逆频率再平衡（GroupBalance）相对 ERM 是否改善最差赛事的候选 Top-3，
且不损害总体 Top-3？

- 指标是**教练动作在候选池内的 Top-3 命中**，不是胜率。
- 绝对 Top-3 因冻结候选池/base logits 的 as-of 泄漏而偏乐观，
  **只作背景；判定只看同决策上的配对差值**（沿用 `docs/selector_loto_protocol.md` §4）。
- 不修改 `draft_server.py`、selector checkpoint 或任何部署配置。
- 本轮只有 ERM / GroupBalance 两臂：第一轮的 GroupDRO 未过双 seed、CVaR 明确负向，不重复。

## 2. 数据与冻结件

- 直接加载 `runs/selector_loto_rows.pt`（`wide` 行）与 `runs/selector_loto_cache.pt`；
  两者由冻结 v12 PPO + v12/v9 BC ensemble + 关系/meta 先验生成，含 58,880 决策。
- 与 `scripts/experiment_loto_selector.py:459-480` 相同方式重建 `data`/`table`
  用于分路构成特征手术；`prematch_games_raw.jsonl` 本机不存在，使用空 jsonl
  （v29np 配置会 `drop_player` 删除 20 维玩家特征，行等价，见
  `docs/selector_window_sweep_protocol.md` §4.3）。
- v29np 特征手术：`append_composition` + `drop_player(rows, 6)`，input_dim=30。
- 相位模型与部署一致：`ban = SetAttentionRanker`，`pick = MaskedMLP`
  （`evaluate_selector_v27.py:152-189`）。
- 白名单：沿用 8 个五 Ban 赛事；缓存中 600 条不属于白名单的决策（league 20240004）
  **显式剔除**，与第一轮实验的 58,280 决策口径一致。
- 组标签：`league_of[row["di"]]`，由 `match_id→league_id` 精确映射生成。

## 3. 切分协议

### 3.1 主协议 R：滚动起点 + 累积测试

与 `docs/group_dro_protocol.md` §3.1 完全一致：`C ∈ {2025-09-01, 2026-01-01,
2026-04-01, 2026-06-01, 2026-08-01}`；train = 白名单赛事中 `date < C` 的系列赛，
val = train 中按日期排序后最后 10% 的系列赛（整场切分），
test = `date >= C` 的所有白名单系列赛（累积窗口）。
同一 `match_id` 的 20 个决策必须同属一个 split。

### 3.2 副协议 F：按赛事前向链

与 `experiment_loto_selector.py:505-511` 的 forward 模式一致：
`j=2..7`，train = `T0..T(j-2)`，val = `T(j-1)`，test = `Tj`。

### 3.3 统计单位

- 每个 fold 内，两臂在同一批决策上产 Top-3 hit 向量。
- 折级差值 → `cluster_boot_delta`（5,000 次，seed 0）按**切点/赛事**重采样，
  **不是决策级 bootstrap**。

## 4. 臂与训练

| 臂 | 训练目标 |
|---|---|
| **ERM** | 有效行（专家在候选池内）的 listwise NLL 等权平均 |
| **GroupBalance** | 先算每行 NLL，再按赛事取组均值，组均值等权平均（静态逆频率权重 `w_i = N/(G·n_g)`） |

- 共享 `DraftPolicy` 之外的全部条件：同一 rows、同一模型、同一 seed、同一 step 预算、
  同一早停口径（**未加权的 val NLL**）。
- 超参沿用 `experiment_loto_selector.py:419-425, 535-536`：
  steps=250、batch=256、val_every=25、patience=60、lr=wd=1e-3、label_smooth=0、
  seed ∈ {42, 43}（seed 公式 `sd*100 + PHASE_SEED_OFFSET[phase]`）。
- `GroupBalance` 对**每个 batch**重新按组内样本数计算权重（组样本数按当前训练集全程固定），
  val loss 始终用未加权口径，与训练目标解耦。
- 每折、每相位、每臂、每 seed 输出逐决策 Top-1/Top-3 hit 向量。

## 5. 指标与判定

- 每折每臂：`overall_top3`（test 全量 hit 均值）、按赛事的 `groups[g].top3`、
  `worst_group_top3 = min_g groups[g].top3`（仅 R；组决策数 ≥200）、
  `mean_group_top3`（组等权）。
- 主对比 = **GroupBalance − ERM**，主指标 = R 的 `worst_group_top3`。
  **相位合并口径（运行前写定）**：先在每个 cutoff 上分别算 ban / pick 的逐折配对差值，
  再对两相位取算术平均得到一个 cutoff 级差值；预注册规则作用于这 5 个 cutoff 级差值。
  ban / pick 分相位结果另报，不单独作为主判定。
  - **正向证据**：折级差值 ≥4/5 为正 **且** cluster bootstrap 95% CI 下界 > 0；
  - **护栏**：若 `overall_top3` 差值的 CI 下界 < −0.01（总体下降超过 1pp），
    标记 `guarded_negative`，不得推荐；
  - 其他情况记为 `no_evidence`，表述为「未观察到增益」，**不得**说「证明无效」。
- F 为副协议（单赛事 test，无最差赛事段）：只报告 `overall_top3` 配对差值、符号与 CI，
  与主判定无关但作为外推复核；F 必须双 seed。
- 绝对 Top-3 数值只作背景展示，不参与任何比较（池子泄漏）。

## 6. 边界

1. 若 R 的正向只在 seed42 出现、seed43 复核失败，按第一轮教训记为 `no_evidence`。
2. 共享 as-of：英雄表 / 候选池 / base logits 对所有 split 共用，存在轻微泄漏；
   两臂共享完全相同的 rows，配对比较仍然公平。
3. 本轮只复核「静态逆频率」机制；不重跑自适应 DRO / CVaR。
4. 正向结果也不改变部署：没有胜率证据，且 Top-3 天花板受候选池限制。
5. 组标签只按赛事；版本 / BO 赛制交叉组不在本轮。

## 7. 复现

```bash
.venv_llm\\Scripts\\python.exe -I scripts/experiment_selector_group_balance.py \
  --protocol both --seeds 42 43 --steps 250 \
  --report reports/selector_group_balance_results.json
.venv_llm\\Scripts\\python.exe -I scripts/report_selector_group_balance.py \
  reports/selector_group_balance_results.json --out reports/selector_group_balance_results.md
```

## 8. 已知风险

- 缓存文件约 437MB，加载 + rows 重建与 `append_composition` 可能耗时数分钟。
- 88 次训练（2 相位 × 2 臂 × 2 seed × 11 折）在 CPU 上可能需要较长墙钟时间；
  脚本支持 `--folds` 分段与 `--resume` 断点续跑。
