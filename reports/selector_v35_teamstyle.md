# v35：滚动 as-of 队伍风格（pick 头首个双窗口正收益）

> BPCoach（CSCW 2024）的 F5「打法风格」+ Markov「对手选人预测」是我们文档里
> 自己承认的缺口。README 也记着"队伍级静态先验已实测为负"。区别在于**语义**：
> 静态先验是身份，滚动 as-of 是状态。

## 1. 特征

对每个决策，只用**该日期之前**该队最近 40 局（严格 `< date`，不用本系列赛）：

```
own_pref[h] = (c + α·g[h]) / (n + α)      α = 20，向全局频率收缩
opp_pref[h]
pref_diff   = opp_pref - own_pref
own_style_cos = cos(队伍近期能力风格向量, cap(h))
opp_style_cos = cos(对手近期能力风格向量, cap(h))
```

5 维，全部 as-of，无泄漏。

## 2. 结果

| | 10 月（1,650） | 11 月 forward（440） | 两窗口平均 |
|---|---:|---:|---:|
| pick：v29np（无风格） | 47.27 | 42.05 | 44.66 |
| **pick：v35（+风格）** | **47.82**（+0.55，CI `[-0.18,+1.27]`） | **42.50**（+0.45） | **45.16** |
| ban：v31raw（无风格） | 52.97 | **51.14** | **52.06** |
| ban：v35（+风格） | 52.42（−0.55） | 50.00（−1.14） | 51.21 |

- **pick 头两个窗口都是正的**（+0.45~+0.55pp），是这轮工作里唯一做到的；
- **ban 头两个窗口都是负的**，风格信息对 ban 是噪声（ban 更依赖结构缺口，而不是对手习惯）；
- 11 月 forward 用的是修复后的回放（880 决策、team_id 记账）。

## 3. 部署组合

| 组件 | 权重 | 10 月 | 11 月 |
|---|---|---:|---:|
| ban | `runs/selector_v31raw_ens_ban.pt` | 52.97 | 51.14 |
| pick | `runs/selector_v35_ens_pick.pt` | 47.82 | 42.50 |
| 合计 | | **50.40** | **46.82** |

两窗口平均 **48.61%**（上一版 v31raw+v29np 为 48.36%，v25 为 45.63%）。

### serve 全量回放（1,650×2）

| 头 | 离线 | serve |
|---|---:|---:|
| ban（v31raw） | 52.97 | 52.12 |
| pick（v35） | 47.82 | 47.33 |
| 合计 | 50.40 | **49.73** |

pick 的离线增益（+0.55）到 serve 只剩 **+0.12**（v29np 的 serve 是 47.21），
说明风格特征在逐状态推理下打了折扣——与既有的 serve↔离线落差同源。

## 4. 局限（诚实标注）

- pick 的 +0.5pp 在 10 月配对 CI 是 `[-0.18, +1.27]`，**不显著**；11 月样本 440 个决策，
  标准误约 2.4pp，也不显著。所以这是"方向一致的两个小正号"，不是已证实的增益；
- **而且 serve 端只兑现了 +0.12pp**，实盘收益不确定；
- 风格向量用的是**英雄频率 + 能力余弦**，不是教练访谈里的完整打法语义（分推/抱团/前压）；
  真正的风格标签需要训练赛或逐局经济数据；
- as-of 窗口 40 局、收缩 α=20 都是拍的，没做敏感度分析。

## 5. 工程改动

`selector_runtime.py` 新增 `team_style` 通道：
checkpoint 里带 `team_style: true` 时，serve 端按 `set_team_context(blue_team, red_team, date)`
现算这 5 列；未设置上下文时输出全 0（优雅降级）。

`forward_nov.py` 每局注入 `camp1_team / camp2_team / match_date`。

复现：

```bash
python scripts/evaluate_selector_v35_teamstyle.py --seeds 42 43 44 45 \
  --save-prefix runs/selector_v35_ens --out reports/selector_v35_teamstyle.json
python scripts/patch_v31_checkpoint_meta.py runs/selector_v35_ens_ban.pt runs/selector_v35_ens_pick.pt
python scripts/forward_nov.py --history <archive> --pool \
  --selector-ban runs/selector_v35_ens_ban.pt --selector-pick runs/selector_v35_ens_pick.pt \
  --out reports/forward_selector_nov_v35.json
```
