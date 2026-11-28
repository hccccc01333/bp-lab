# 结论：在部署 selector 架构上复核 GroupBalance 未观察到增益（2026-11-20）

> 预注册协议：[docs/selector_group_balance_protocol.md](../docs/selector_group_balance_protocol.md)
> 逐折数据与配对统计：[reports/selector_group_balance_results.md](selector_group_balance_results.md)
> 结果 JSON（gitignore）：`reports/selector_group_balance_results.json`

## 1. 做了什么

把「跨赛事分布鲁棒 BP 决策学习」第一轮在 `DraftPolicy`（全英雄候选、回放 BC 目标）上发现的
「赛事逆频率再平衡 GroupBalance 改善最差赛事段 +1.52pp」平移到**部署同架构 selector**
上复核：冻结 LOTO 候选池与 base logits，v29np 特征手术（wide 池 + 分路构成、去玩家），
ban=`SetAttentionRanker` / pick=`MaskedMLP`，只改 listwise 训练目标（ERM vs GroupBalance）。
按同一 R（5 个滚动起点 + 累积测试）与 F（6 折赛事前向链）协议，双 seed 42/43，
共 88 次训练，指标为候选池内教练动作 Top-3 命中。

## 2. 结果（GroupBalance − ERM，折级 cluster bootstrap）

| 协议 | 指标 | Δ [95% CI] | 正折 |
|---|---|---:|---:|
| R 主 | worst-group Top-3 | −0.08pp [−0.32, +0.06] | 3/5 |
| R | overall Top-3 | −0.05pp [−0.11, +0.02] | 1/5 |
| R | mean-group Top-3 | −0.05pp [−0.10, +0.01] | 1/5 |
| F 副 | overall Top-3 | −0.03pp [−0.15, +0.08] | 3/6 |

两臂绝对 Top-3 在多数折上相差不到 0.5pp；ban / pick 分相位也没有一致符号。
按预注册规则（≥4/5 正折且 CI 下界 > 0），R 与 F 均判为 `no_evidence`。

## 3. 怎么读

- **第一轮增益没有迁移到 selector**。同一份赛事分组、同样的 R/F 切分、同样的双 seed
  与判定规则，只在模型/目标上换成部署 selector 后，效应缩到 ≈0 且 CI 跨 0。
  这说明 +1.52pp 更可能是 `DraftPolicy` 全英雄回放目标的特性，而非通用的「小赛事欠训练」现象。
- **机制上说得通**：selector 的 row 特征已经把冻结 base logits、关系先验、91m meta
  和采样 hits 烘焙进去，GroupBalance 只改变 listwise 头部的每样本权重；250 step 的
  短预算下，4 倍左右的组权重差异不足以改变排序结果。
- **`no_evidence` 不等于「证明无效」**：CI 上界约 +0.06pp（R）/ +0.08pp（F），
  只能说明在部署同款预算下不存在可检出的 ≥0.1pp 级增益。
- **绝对 Top-3 只作背景**：候选池与 as-of 特征对两臂共享，配对比较公平，但绝对值偏乐观
  （如部分折 0.56–0.61），不可当作线上表现。

## 4. 决策

1. **不改部署**：selector checkpoint、候选池、`draft_server.py` 全部保持不变。
2. **关闭赛事级 group reweighting 这条线**：在 selector 上既没有主指标增益，也没有护栏风险；
   继续调 η / 组权重只会增加事后搜索空间，违反预注册原则。
3. 跨赛事分布鲁棒 BP 决策学习的最终结论更新为：**方法在浅层全英雄策略上有限正向，
   在部署 selector 上未复现**。不据此启动博弈论扩展线（仍没有可信博弈效用）。

## 5. 边界

- 本机缺 `prematch_games_raw.jsonl`，按 `docs/selector_window_sweep_protocol.md` 的做法用空文件；
  v29np 会删除 20 维玩家特征，行等价。
- 只复核 GroupBalance；自适应 GroupDRO / CVaR 不重复（第一轮已分别为复核失败 / 明确负向）。
- 不报告胜率、部署收益或 selector 相对基线的绝对提升；所有数字都是教练动作一致率。
- 结果 JSON 被 `.gitignore` 排除；可读交付为 MD 报告、预注册协议与复现命令。

## 6. 复现

```bash
.venv_llm\Scripts\python.exe -I scripts/experiment_selector_group_balance.py \
  --protocol R --seeds 42 43 --steps 250 \
  --report reports/selector_group_balance_results.json
.venv_llm\Scripts\python.exe -I scripts/experiment_selector_group_balance.py \
  --protocol F --folds F_2 F_3 F_4 --seeds 42 43 --steps 250 \
  --report reports/selector_group_balance_results.json --resume
.venv_llm\Scripts\python.exe -I scripts/experiment_selector_group_balance.py \
  --protocol F --folds F_5 F_6 F_7 --seeds 42 43 --steps 250 \
  --report reports/selector_group_balance_results.json --resume
.venv_llm\Scripts\python.exe -I scripts/report_selector_group_balance.py \
  reports/selector_group_balance_results.json --out reports/selector_group_balance_results.md
```
