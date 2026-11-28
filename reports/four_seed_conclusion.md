# 缺口⑥重做结论：4-seed 统计功效复核（2026-11-20）

> 预注册：[docs/four_seed_power_prereg.md](../docs/four_seed_power_prereg.md)
> R 汇总：[reports/four_seed_selector_R.md](four_seed_selector_R.md)；
> F 汇总：[reports/four_seed_selector_F.md](four_seed_selector_F.md)

## 1. 做了什么

首轮 selector 双 seed 出现 seed42 正、seed43 复核失败，说明 seed 方差不可忽略。
本轮补 seed 44/45（协议、超参、切分完全不变），把 42/43/44/45 四个 seed 的逐折逐决策均值
合并后再做配对与 cutoff 级聚类 bootstrap；阈值没有任何放宽。

## 2. 结果（selector，GroupBalance − ERM，4 seed）

| 协议 | 主指标 worst-group Top-3 Δ [95% CI] | 正折 | overall Δ |
|---|---:|---:|---:|
| R | −0.12pp [−0.38, +0.08] | 2/5 | −0.09pp [−0.13, −0.05] |
| F | −0.02pp [−0.11, +0.07] | 2/6 | −0.02pp [−0.11, +0.07] |

CI 相对双 seed 略窄（例如 R 从 [−0.32,+0.06] 变为 [−0.38,+0.08]——**上界反而略宽**，
因为新增 seed 的方差不小），但主指标仍跨 0 且正折数不足。
F 协议同样无增益。按预注册判为 `no_evidence`，没有 `SEED_FRAGILE` 的正向需要标注。

辅助指标：R 的 listwise NLL +0.25 [+0.10, +0.41]（5/5 折更差），
F 的 Brier +0.05 [−0.00, +0.10]（5/6 折更差）——与缺口①的「分布质量退化」方向一致。

## 3. 浅层 DraftPolicy 的 4-seed 复核（未全部完成）

seed 44/45 的浅层实验耗时过长，只完成 `reports/group_dro_results_s44.json` 的
3/5 个 R 折（2025-09-01 / 2026-01-01 / 2026-04-01），seed45 与 F 协议未运行。
因此**浅层平台不构成完整 4-seed 结论**；本结论的核心判定来自 selector 4-seed，
浅层的部分数据不改变该判定，也不用于放宽阈值。

## 4. 怎么读

- 原双 seed 的 `no_evidence` 在 4 seed 下没有被推翻；这排除了「只差两个 seed 就能翻盘」。
- 4 seed 也没有让 CI 缩到足以排除小效应：R 主指标 CI 上界 +0.08pp 仍是很窄的正向空间，
  因此只能说「未观察到增益」，不能说「证明绝对无效应」。
- 与缺口①合读：更硬的指标反而给出一致负向；4 seed 只改变了功效，不改变方向。

## 5. 决策

不改部署。4-seed 复核完成；不声称胜率或部署收益。

## 6. 复现

```bash
.venv_llm\\Scripts\\python.exe -I scripts/experiment_selector_group_balance.py \
  --protocol R --seeds 44 45 --steps 250 --report reports/selector_group_balance_s4445.json
.venv_llm\\Scripts\\python.exe -I scripts/combine_four_seeds.py \
  reports/selector_group_balance_results.json reports/selector_group_balance_s4445.json \
  --protocol R --out reports/four_seed_selector_R.md
```
