# 缺口②重做结论：把干预前移到 base 策略（2026-11-20）

> 预注册：[docs/upstream_base_intervention_prereg.md](../docs/upstream_base_intervention_prereg.md)
> 对比：[reports/upstream_base_comparison.md](upstream_base_comparison.md)

## 1. 做了什么

此前 selector 实验只改排序头部的样本权重，base logits / 候选池冻结。
本轮用 `train_bc_seq.py --group-balance` 重训两臂 seq BC base（ERM / GroupBalance，
seed 42/43），只重算 `logits12` 并重建 rows（PPO、v9、先验、hits 全部沿用冻结缓存），
再在完全相同的 v29np selector 头部（ERM、250 step、R 协议 5 cutoff、双 seed）上评测。

## 2. 结果（GB-base − ERM-base）

| 指标 | Δ [95% CI] | 正折 |
|---|---:|---:|
| worst-group Top-3 | −0.13pp [−0.37, +0.11] | 2/5 |
| overall Top-3 | **−0.54pp [−0.72, −0.38]** | 0/5 |
| listwise NLL | **+1.07 [+0.86, +1.32]**（更差） | 5/5 |
| Brier | **+0.20 [+0.10, +0.29]**（更差） | 5/5 |

按预注册规则判为 `no_evidence`。更值得注意的是：前移后的总体一致率**显著下降**，
概率质量在 5/5 折上一致退化，方向与缺口①的头部实验一致且更强。

## 3. 怎么读

- 「小赛事欠训练所以再平衡会帮忙」的直觉在 base 训练上也不成立；
  逆频率加权反而使 base 对主流赛事的拟合变差（NLL 上升），并传导到 selector 的候选质量。
- 因为两臂都重训且配置逐字相同，G−E 排除了「重训本身」的混淆；
  与冻结 base 的绝对差（两臂都约 −3pp）只是缺少玩家特征的副产品，不参与判定。
- 本机没有 `prematch_games_raw.jsonl`，新 base 不是部署 v12 同配置；
  因此本轮回答的是**机制**问题，不是线上增益，不能写部署收益。

## 4. 决策

不改部署，关闭「把赛事再平衡前移到 base」这一变体。
结合缺口①：无论改头部还是改 base，GroupBalance 都没有 Top-3 增益，
且在适当评分规则上一致更差。这是比「测不出来」更强的负向证据。

## 5. 复现

```bash
# base 训练见 docs/upstream_base_intervention_prereg.md §5
.venv_llm\Scripts\python.exe -I scripts/rebuild_base_cache.py --base runs/bc_seq_v12erm42 \
  --base2 runs/bc_seq_v12erm43 --cache-out runs/selector_loto_cache_erm.pt \
  --rows-out runs/selector_loto_rows_erm.pt
# GB 臂同理（v12gb42/v12gb43）
.venv_llm\Scripts\python.exe -I scripts/experiment_selector_group_balance.py \
  --protocol R --arms ERM --seeds 42 43 --steps 250 \
  --cache runs/selector_loto_cache_erm.pt --rows runs/selector_loto_rows_erm.pt \
  --report reports/upstream_base_erm.json
.venv_llm\Scripts\python.exe -I scripts/compare_upstream_bases.py \
  reports/upstream_base_erm.json reports/upstream_base_gb.json \
  --out reports/upstream_base_comparison.md
```
