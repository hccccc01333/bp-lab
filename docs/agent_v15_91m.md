# v15：91m 逐日英雄 meta 先验

> 数据源：`苏苏的荣耀助手`（`pvp.91m.top` / `api.91m.top`）。  
> 这是目前第一个在 **中等样本（10 月 3,300 决策）** 上显著为正、且通过打乱英雄标签对照的外部先验：  
> **v12 Top-3 43.18% → 44.45%（+1.27pp，95% CI [0.61, 1.94]）**。

---

## 1. 数据源

公开页面：`https://pvp.91m.top/?gameType=wzry`  
公开 API：`https://api.91m.top/hero/app`

### 1.1 已抓公开数据

| 数据 | 规模 | 用途 |
|---|---:|---|
| `getHeroChartsLog` 逐日英雄数据 | **1,133,587 行**，133 英雄，2019-09-28 → 2026-11-09 | **逐日 as-of-date meta 先验** |
| 段位覆盖 | 巅峰千强 292,821 / 1350+ 268,055 / 全分段 238,395 / 顶端排位 209,307 / 赛事 125,009 | 分环境 meta |
| `getRanking aid=0` | 133 英雄当前统计 | Ban/Pick/胜率/BPRate/前后期/评分 |
| `getHeroUpdate` | 30 条版本公告 | patch 日期/英雄/装备 |
| `getHeroInfo` | 133 英雄当前详情 | 关系/表现/热度 |
| `getRanking` 其他 aid | 玩家/装备/皮肤/战力/召唤师技能/分路 | 辅助数据 |

逐日字段（每个英雄 × 每个段位）：

- 胜率、出场率、禁用率；
- 热度；
- 更新标记（`有更新` 日期）。

### 1.2 公开接口清单

已测试的公开 `type`：

```text
getAppInfo, getAppHome, getRanking, getHeroUpdate,
getHeroChartsLog, getHeroInfo, getSearch, getFarmingTables,
getHeroProficiency, getCivilwarMatchInfo, getHistory,
getExplorer (POST extraData), getShortUrl
```

`getRanking` 的 `aid`：

| aid | 内容 | 行数 |
|---:|---|---:|
| 0 | 英雄统计 | 133 |
| 2 | 玩家排行 | 100 |
| 3 | 装备统计 | 115 |
| 7 | 巅峰分数 | 4 |
| 16 | 英雄趋势 | 133 |
| 18 | 皮肤 | 967 |
| 19 | 英雄战力 | 133 |
| 22 | 召唤师技能 | 11 |
| 23 | 分路 | 5 |

登录态接口（**未抓**）：

```text
method=game&type=getGameHome / getGameBP / getGameBPFile
getGameDashboard / getGamePrediction / getTeamInfo
type=getChallenge
```

这些返回“登录状态已失效”，不做绕过。

---

## 2. 特征

对每个 KPL 比赛日 D：

- 只使用 `date < D` 的逐日数据；
- 取 `赛事` 段位最近 30 天的英雄胜率/出场率/禁用率；
- 对每个日期做**横截面 z-score**（133 英雄内）；
- 三个 z-score 取平均，作为该英雄当天的 meta 先验；
- 只加到 Pick1/Pick2 和二轮 Ban（不加大轮 Ban）。

这避免了之前营地“赛事”快照的泄漏问题：**严格 as-of-date**。

---

## 3. 中等样本结果

模型：v12 rolling（训练截止 2026-09-30）。  
先验参数在 **9 月** 调，10 月只评估一次。

| 方案 | Top-1 | Top-3 | Log loss |
|---|---:|---:|---:|
| v12 base | 24.97% | 43.18% | 3.0325 |
| **+ 91m 赛事 30d meta** | **25.21%** | **44.45%** | **3.0260** |

配对 bootstrap（Top-3）：

```text
+1.27pp, 95% CI [+0.61, +1.94]
```

分阶段：

| 阶段 | base Top-3 | after Top-3 |
|---|---:|---:|
| Pick | 40.12% | **41.33%** |
| Ban | 46.24% | **47.58%** |

### 3.1 打乱英雄标签对照

把每个日期的 hero 向量随机置换 20 次，保持分布不变：

| 指标 | 值 |
|---|---:|
| 真实 ΔTop-3 | **+1.27pp** |
| 置换均值 | -0.66pp |
| 置换 95% 区间 | [-1.25, +0.06] |
| 真实值百分位 | **100%**（20/20 次置换都低于真实值） |

说明增益来自**英雄身份与 meta 的对应关系**，不是“随便加一个先验”。

### 3.2 v9 对照

v9 rolling 42.12% → 42.24%（+0.12pp，CI 跨 0）。  
91m 先验主要补的是 **v12 的 lineup/patch 表征**，不是替代 v9。

---

## 4. Forward test

2026-11-07 TTG 4:0 LGD（80 决策）：

| 方案 | Top-1 | Top-3 | Log loss |
|---|---:|---:|---:|
| v12 full | 22.50% | 40.00% | 3.2256 |
| + 91m meta | **25.00%** | **42.50%** | **3.1733** |

2026-11-08 TTG 3:4 WB（archive 补齐后 6 局 / 120 决策）：

| 方案 | Top-1 | Top-3 | Log loss |
|---|---:|---:|---:|
| v9 | 18.33% | 39.17% | **3.4396** |
| v9 + 91m meta | 19.17% | 39.17% | 3.4477 |
| v12 full | **24.17%** | 39.17% | 3.7655 |
| v12 + 91m meta | 22.50% | **40.00%** | 3.7530 |
| v12 + 关系 + 91m meta | 22.50% | **40.00%** | **3.7490** |

两场可比合计（11-07 80 + 11-08 120 = 200 决策）：

| 模型 | Top-3 |
|---|---:|
| v9 | **42.00%** |
| v9 + 91m meta | 41.83% |
| v12 full | 39.50% |
| v12 + 91m meta | 41.00% |

- 11-07 上 91m meta 明显提升，11-08 上只提升 0.83pp；
- 200 决策合计 v9 仍最高，v12+meta 已追到 41.00%；
- 样本仍小，且两场不是同一时间窗，不能据此改默认。

### 4.1 11 月 out-of-sample：560 决策

11-01 至 11-08 的 6 场可比比赛（560 个决策，跳过 BP 顺序异常的 11-01/11-05）：

| 模型 | Top-3 |
|---|---:|
| v9 full | 39.64% |
| **v9 full + 91m meta** | **42.14%** |
| v12 full | 34.29% |
| v12 full + 91m meta | 36.07% |

配对 bootstrap（Top-3）：

```text
v9+meta − v9:  +2.50pp, 95% CI [+0.71, +4.29]
v12+meta − v12: +1.79pp, 95% CI [+0.18, +3.57]
```

结论：

- **v9 + 91m meta 是 11 月最强组合**：42.14%，比 v9 base 高 2.5pp；
- v12+meta 也提升，但仍明显低于 v9+meta；
- 10 月是 v12+meta 更强（44.45%），11 月是 v9+meta 更强（42.14%）；
- 当前最稳的部署候选是 **v9 + 91m meta**，页面用
  `--no-lineup-runtime --meta-daily data/processed/91m/meta_prior.npz --meta-alpha 0.4`；
- v12+meta 保留为 lineup 场景候选，不做默认。

---

## 4.2 Ban head 初试（负结果）

目标：把 Ban Top-3 从 ~32% 提到 40%+。  
做法：v9 序列 logits + 91m meta + 角色/阶段/人数特征，LightGBM 二分类 rerank。

| 训练 | 测试 | base Ban Top-3 | Ban head Top-3 |
|---|---|---:|---:|
| 9 月（390 bans） | 10 月（1,650 bans） | **46.12%** | 41.88% |
| 9 月–10/15（1,510 bans） | 10/15–10/31（530 bans） | **44.53%** | 43.96% |

结论：**tabular reranker 不采纳**。base logit 已经很强，简单 GBM 反而过拟合；Ban 的体系/封锁逻辑需要**序列模型或 D4.0 Ban 蒸馏**，不是加几个 candidate 特征。

## 5. 怎么用

单场评分：

```bash
python scripts/score_today_match.py \
  --match-json <match.json> \
  --raw-games <raw.jsonl> \
  --model-dir runs/agent_kpl_v12_full \
  --meta-daily data/processed/91m/meta_prior.npz \
  --meta-alpha 0.4 \
  --out reports/today_v12_91m.json
```

页面可选开启：

```bash
python scripts/draft_server.py --port 8787 \
  --raw-games <raw.jsonl> \
  --patch-descriptors data/processed/patch_descriptors.npz \
  --meta-daily data/processed/91m/meta_prior.npz \
  --meta-alpha 0.4
```

默认仍不启用；先继续 forward 验证。

---

## 6. 产物

```text
data/processed/91m/hero_daily.parquet          # 1,133,587 行逐日面板
data/processed/91m/hero_current.parquet        # 133 英雄当前统计
data/processed/91m/hero_info.parquet           # 133 英雄详情
data/processed/91m/hero_update_dates.parquet   # 2,373 条英雄更新日期
data/processed/91m/patch_updates.parquet       # 30 条版本公告
data/processed/91m/meta_prior.npz              # date -> 124 维 runtime 先验
reports/91m_meta_prior.json
reports/91m_meta_prior_v9.json
reports/91m_build.json
```

---

## 7. 边界

- 91m 是第三方整理站，不是官方；数据以其页面为准；
- 逐日历史是**当前快照的历史序列**，如果站点回改历史会有偏差；
- `赛事`段位包含 KPL/挑战者杯，能作为 as-of 先验，但不能保证与下一场完全同分布；
- 只抓公开接口，未绕过登录；
- 10 月 3,300 决策是中等样本，但仍是单一时间窗；需要 11 月继续 forward。
