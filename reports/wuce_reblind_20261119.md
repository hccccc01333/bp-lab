# 无策 BP D4.0 重新盲测（2026-11-19）：当前部署模型 vs 外部系统

> 对 2026-11-10 旧盲测（[wuce_pilot_20261110.md](wuce_pilot_20261110.md)）的更新：
> 同一批 20 局 KPL 局面，**我方换成当前部署的 selector v29np**，无策侧重新调用实时接口，
> 双方都传入完整的本局 BP 上下文。结论：**v29np 全面显著领先**，推翻旧盲测"整体打平"的结论。

测试日期：2026-11-19
网站：`https://wucebp.top/`（Pro 3.0 / D4.0，网页接口 `/api/ai/decide`）

---

## 1. 方法（与旧盲测的关键差异）

- 状态：`runs/wuce_bench_20.json`，20 局 KPL BO7 第 1 局，每局 20 个决策 = **400 决策**；
- 指标：教练实际动作是否落在 AI 的 Top-1 / Top-3 推荐中（与教练决策一致率）；
- 无策侧：**实时调用** `/api/ai/decide` 的 `decisionMeta.topCandidates`，
  通过页面动态签名的 CSRF token 鉴权；传入 `availableHeroes / myPicks / enemyPicks /
  myBans / enemyBans / allPicks / allBans / aiSide`，双方看到相同的本局已用池；
- 我方侧：**当前部署的冻结 selector v29np**（ban = `selector_v29_ens_ban.pt` attention 头，
  pick = `selector_v29np_ens_pick.pt` MLP 头，8-seed 集成），经 `forward_nov.py` 相同的 serve 路径打分；
  11 月阵容不在本地档案，按部署现实使用 unknown-player embedding；
- 与旧盲测不同：旧盲测用 v9/v12 且未传队伍/系列赛上下文；本次模型更强、上下文更对等。

## 2. 结果（400 决策，配对样本）

| 模型 | 整体 Top-1 | 整体 Top-3 | Ban Top-1 | Ban Top-3 | Pick Top-1 | Pick Top-3 |
|---|---:|---:|---:|---:|---:|---:|
| 无策 D4.0 | 17.8% | 33.2% | 18.5% | 36.0% | 17.0% | 30.5% |
| **ours v29np** | **25.0%** | **44.8%** | 20.5% | **43.5%** | **29.5%** | **46.0%** |
| 差（ours − D4.0） | +7.2pp | **+11.5pp** | +2.0pp | **+7.5pp** | +12.5pp | **+15.5pp** |

**配对 bootstrap（整体 Top-3，ours − D4.0）**：
`+11.50pp, 95% CI [+5.99, +16.75]`——置信区间不跨 0，差异显著。

## 3. 结论

1. **当前部署模型 v29np 在这批 400 决策上全面显著优于无策 D4.0**：整体 Top-3 44.8% vs 33.2%，
   Ban / Pick 两阶段都领先，Pick 差距尤其大（+15.5pp）。
2. **与 11-10 旧盲测结论不同**：旧盲测整体打平、D4.0 Ban 更强；本次 v29np 的 Ban 也反超。
   原因：① 模型从 v9/v12 升级到 v29np；② 本次上下文传得更完整对等。
   这提示旧结论只对当时的旧模型成立。
3. **这是"与教练动作一致率"，不是胜率，也不是"AI 打败教练"**。见 [0.3 表述边界](../README.md#03-表述边界)。

## 4. Caveat

- 全部为每局 BP 第 1 局（无 Fearless 跨局已用池）；不是完整 BO7 系列赛；
- ours 的 44.8% 高于 11 月 forward 的 38.53%（selector-only），因为前者是单局、后者是完整系列赛状态，
  **两个数字评估集不同，不可混比**；
- 无策接口为黑盒，其内部是否使用队伍/meta 先验不可验证；我方使用 unknown-player embedding；
- 400 决策样本仍有限；接口为一次性实时抓取，结果快照见 `reports/wuce_reblind_20261119.json`。

## 5. 复现

```text
scripts/wuce_reblind_20261119.py            # --stage wuce / ours / report
runs/wuce_bench_20.json                     # 状态
reports/wuce_reblind_wuce_raw.json          # 无策实时抓取结果
reports/wuce_reblind_ours_raw.json          # v29np 打分结果
reports/wuce_reblind_20261119.json          # 合并结果 + 配对 bootstrap
```

无策接口仅用于本次低频盲测，不进入训练管线。
