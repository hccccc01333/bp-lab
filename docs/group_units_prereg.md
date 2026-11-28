# 预注册协议：鲁棒单元的替代定义（2026-11-20）

> 状态：**预注册完成，尚未运行**。
> 对应「跨赛事分布鲁棒 BP 决策学习」缺口③：此前 group 只有 tournament id，
> 而 R 里 worst group 几乎总是样本最小的 26 年总，可能是样本量 artifact。
> 本轮在不重算冻结缓存、不改模型/预算的前提下，只替换 GroupBalance 的组定义。

## 1. 问题

- 原组标签 `league_id` 把「赛事」当作分布漂移单元；但漂移也可能来自版本补丁或赛制。
- 若换一种鲁棒单元后 GroupBalance 出现稳定增益，说明原零结果至少部分是分组口径造成的；
  若全部替代口径都是 `no_evidence`，则「赛事级再平衡无效」的结论更稳健。

## 2. 固定不变的部分

- 冻结 LOTO cache + rows；v29np；ban=attn / pick=mlp；250 step；双 seed 42/43；
  R 的 5 个 cutoff 与累积 test；val=train 末尾 10% 系列赛。
- 两臂 ERM / GroupBalance；GroupBalance 权重 `w_i = N/(G·n_g)`；
  val 早停始终用未加权 NLL。
- 指标、聚类 bootstrap（5,000 次、seed 0）、判定规则与
  [docs/selector_group_balance_protocol.md](selector_group_balance_protocol.md) 完全相同。

## 3. 替代组定义（运行前写定）

| mode | 组标签 | 预期规模 |
|---|---|---|
| `tournament`（控制，已有结果） | `league_id` | 8 组 |
| `patch` | `patch_calendar.npz` 的 `patch_id`（白名单覆盖 11–33） | 约 23 组 |
| `tournament_patch` | `{league_id}|p{patch_id}` | 约 50–70 组 |
| `bo` | `BO{bo}`（5-Ban 池内只有 BO5 / BO7；BO9 仅 13 局） | 2 组（+少量 BO9） |
| `tournament_bo` | `{league_id}|BO{bo}` | 约 10 组 |

- patch 映射：`np.searchsorted(patch_days, date) - 1`，与
  `scripts/bp_formula_deep.py:36-41` 同口径；只对 5-Ban 白名单决策计算，100% 可映射。
- 组样本数 <200 的组不进入 worst-group / mean-group（`hits()` 现有规则），
  不足 2 组则跳过该折。

## 4. 判定

- 主对比 GroupBalance − ERM 的 R 最差组 Top-3：≥4/5 正折且 CI 下界 > 0，
  且总体 Top-3 下降不超过 1pp，才记 `positive_evidence`。
- 每个 mode 独立判定，**不做跨 mode 择优**；跨 mode 结果只作稳健性叙述。
  若某个 mode 通过，必须在新留出集复核后才能改变结论。

## 5. 边界

1. `tournament_patch` 的组很细，worst group 可能由极少数歧义决策决定；已设 200 决策门槛。
2. patch 日历的 as-of 与英雄表对所有臂共享，配对比较公平；绝对值不比较。
3. 本轮只换鲁棒单元，不换干预位置、不换目标函数（缺口②/④另行预注册）。

## 6. 复现

```bash
for mode in patch tournament_patch bo tournament_bo; do
  .venv_llm\\Scripts\\python.exe -I scripts/experiment_selector_group_balance.py \
    --protocol R --group-mode $mode --seeds 42 43 --steps 250 \
    --report reports/group_units_${mode}.json
done
```
