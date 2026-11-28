# LOTO 评估协议（v40 后续）

> 本文件记录 `scripts/experiment_loto_selector.py` 的预先注册协议。
> 目的：回答"能力特征到底有没有用"，而不是再加一个 +0.5pp 的结论。

## 1. 为什么要换评估方式

v40 把训练窗口从 2,300 决策扩到 24,400（×11），所有配置反而收敛到
49.3–50.4pp（跨度 1.0pp，n=1,650、SE≈1.2pp = 噪声），且全部低于 8 月单月训练。
结论不是"数据不够"，而是**单窗口上的模型选择落在噪声里**：

- 11 月能力特征 +3.6pp 只有 332 个决策（SE≈3.8pp）；
- 10 月同一特征只有 +0.12pp；
- v21 "扩窗不涨" 与 v40 是同一现象。

因此需要一个能给出稳定评估的协议，并且**先写死决策规则再看结果**。

## 2. 切分

8 个赛事（2025+2026 的 5-Ban 赛事，165–572 局）：

| id | 赛事 | 局数 | 决策数 |
|---|---|---:|---:|
| 20250001 | 25 春季赛 | 572 | 11,360 |
| 20250002 | 25 夏季赛 | 558 | 11,160 |
| 20250003 | 25 年总 | 233 | 4,500 |
| 20250004 | 25 冬季杯 | 168 | 2,880 |
| 20260001 | 26 春季赛 | 569 | 11,380 |
| 20260002 | 26 挑战者杯 | 182 | 2,800 |
| 20260003 | 26 夏季赛 | 555 | 10,900 |
| 20260004 | 26 年总 | 165 | 3,300 |

每折：**6 个赛事训练 + 1 个赛事验证（早停）+ 1 个赛事测试**。
验证赛事取测试赛事时间上的前一个（最早一折取后一个）。没有按月份切分，
不会有"同一个赛事两半"的问题。

对照 v40：v40 的 test=20260004（年总小组赛），val=2026-09（夏季赛），
train=2026 年 1–9 月。LOTO 中 test=20260004 这一折是它的严格超集版本
（train 多了 2025 的赛事），可用来复核 v40 的结论。

## 3. 配置与训练

- 配置与 v40 完全一致：`v25`（base 池）、`v29np`（宽池+构成、去玩家维度）、
  `v31raw`（+8 维能力）、`v35`（+滚动队伍风格）、`v37oo`（+16 维能力交互）。
- ban 头 = SetAttentionRanker，pick 头 = MaskedMLP；特征手术复用 v27/v28/v31/v35。
- 每配置 2 seed（42/43），每 seed 固定 250 个 optimizer step（batch 256），
  val loss 每 25 step 检查一次做早停。step 预算与 v40 的 ~250 step 同量级。
- 候选池与 base logits 来自冻结的 v9/v12（训练到 2026-10-27），全赛事共享。

## 4. 统计口径（关键）

- **只报告配对差值**：同一折、同一批决策上，config − v29np 的 Top-3 hit 差。
  绝对 Top-3 因 base 池泄漏而偏乐观，且不可跨折比较。
- **cluster bootstrap 以赛事为单位**：对 8 个赛事级差值重采样 5,000 次得到 95% CI，
  而不是对决策重采样——后者会把同赛事内的相关性当成独立信息，系统性偏窄。
- 同时报告等权（每赛事一票）与按决策数加权的平均。

## 5. 预注册决策规则

> 保留某特征集，当且仅当 (1) 它在 ≥6/8 折上优于 v29np，且
> (2) 配对 Top-3 差值的赛事级 cluster bootstrap 95% CI 下界 > 0。
> 否则把增益判为噪声，部署回退到 v29np。

规则写在脚本 `RULE_TEXT` 和生成的报告里，由代码自动判定，不允许事后调整。
 `v31raw` 是主问题（能力特征是否有用），`v37oo`/`v35` 是次要问题，用同一规则。

## 6. 已知限制

1. **对称性**：早期折会用后面的赛事训练。回答的是"特征是否真实有效"，
   不是"下个赛事会不会涨"。后者用 `--mode forward`（只用更早赛事训练）另跑。
2. **共享 as-of**：英雄表、91m 日更特征、候选池的 as-of 固定，早期折有轻微泄漏；
   因为所有配置共享，配对比较仍然公平。
3. **筛选规模**：2 seed。若某规则在阈值附近，应补 4 seed 复核后才改部署。
4. **Top-1 不参与决策**：Top-1 长期钉在 29.5/23.5，是信息上限，不是容量问题。

## 7. 复现

```bash
# 一次性缓存（约 20 分钟）
python scripts/experiment_loto_selector.py --build-cache

# 主实验（约 2 小时）
python scripts/experiment_loto_selector.py \
  --configs v25 v29np v31raw --seeds 42 43 --steps 250

# forward-chain 复核
python scripts/experiment_loto_selector.py --mode forward \
  --configs v29np v31raw --seeds 42 43 --steps 250 \
  --out reports/selector_loto_forward.json
```

产物：`reports/selector_loto.json`（逐折明细）、`reports/selector_loto.md`（报告）。

## 8. 最终结果（2026-11-18）

四份报告：`selector_loto`（对称 8 折，v25/v29np/v31raw）、
`selector_loto_secondary`（对称 8 折，v35/v37oo）、
`selector_loto_forward`（forward 6 折，v31raw）、
`selector_loto_forward_secondary`（forward 6 折，v35/v37oo）。

| 相位 | 配置 | 对称 LOTO Δpp / sign | forward Δpp / sign | 判定 |
|---|---|---|---|---|
| ban | v31raw | −0.08 / 3-8 | −0.28 / 1-6（CI 负） | 无收益，forward 更差 |
| ban | v35 | −0.17 / 3-8 | −0.35 / 0-6（CI 负） | 更差 |
| ban | v37oo | −0.07 / 3-8 | −0.32 / 2-6（CI 负） | 更差 |
| pick | v31raw | +0.28 / 4-8 | +0.27 / 4-6 | 无稳定收益 |
| pick | v35 | **+0.39 / 6-8（PASS）** | +0.42 / **4-6（FAIL）** | PASS 未复现 |
| pick | v37oo | **+0.43 / 6-8（PASS）** | +0.36 / **4-6（FAIL，CI 跨 0）** | PASS 未复现 |

**关键读法：** v35/v37oo 在对称 LOTO 的 pick 上过了规则，但在部署相关的
forward-chain 上 sign 掉到 4/6，且增益集中在 2025 赛事与 26 春季/挑战者杯；
最近两个赛事（26 夏季 −0.22/−0.26、26 年总 −0.12/−0.55）均为负。
这是**版本漂移artifact，不是可部署增益**。加上 4 配置 × 2 相位 = 8 次比较的
多重检验问题，边缘 CI（下界 +0.09 / +0.02）不足以改部署。

**结论：能力特征家族（raw / own_opp / 滚动队伍风格）全部关闭。**
部署 ban 头由 `runs/selector_v31raw_ens_ban.pt` 回退到 `runs/selector_v29_ens_ban.pt`
（v29 是无能力特征的原始 ban 头；pick 一直是 `runs/selector_v29np_ens_pick.pt`）。
回退后的 serve / 11 月 forward 核对与启动命令见 [docs/DEPLOYMENT.md](DEPLOYMENT.md)。
唯一在 8 赛事检验中站住的增益是 v25 → v29np 的**宽池 + 分路构成**
（ban −0.58pp 的反向，CI [−0.91,−0.20] 不含 0）。

复现 secondary：

```bash
python scripts/experiment_loto_selector.py --configs v29np v35 v37oo \
  --seeds 42 43 --steps 250 \
  --out reports/selector_loto_secondary.json --report reports/selector_loto_secondary.md
python scripts/experiment_loto_selector.py --mode forward --configs v29np v35 v37oo \
  --seeds 42 43 --steps 250 \
  --out reports/selector_loto_forward_secondary.json \
  --report reports/selector_loto_forward_secondary.md
```
