# v14：营地 App 英雄关系先验

> 通过 安卓模拟器里的官方王者营地 App，用 ADB UI dump 拿到此前 H5 token 拿不到的
> **克制 / 被克制 / 双排 / 三排** 关系。  
> 这是第一个在 10 月留出上超过 v12、且通过“打乱英雄标签”随机对照的外部数据源，但增益很小：
> **43.18% → 43.91% Top-3（+0.73pp）**，Top-1 没有提升。默认不替换 v12。

---

## 1. 数据

来源：官方 App `com.tencent.gamehelper.smoba` 10.114.1028，模拟器 Android 15。

| 数据 | 规模 |
|---|---:|
| 英雄详情页 | **133 / 133** |
| 克制边 | 396 |
| 被克制边 | 399 |
| 双排组合行 | 549 |
| 三排组合行 | 665 |
| 映射到 124 个模型英雄 | 124 |
| 模型英雄内的克制边 | 539 |
| 模型英雄内的双排边 | 680 |
| 模型英雄内的三排 pair 边 | 1,118 |

字段：

- 克制/被克制：`hero, role, index`（页面“克制指数”）；
- 双排：`a, b, pick_gain, win_gain, index`；
- 三排：`heroes[3], index`。

采集方式见 [camp_app_capture.md](camp_app_capture.md) 的“模拟器 UI 路径”。

数据质量：

- 133 个英雄 ID/名称唯一，无重复；
- 双排/三排每一行都包含当前页英雄；
- 双向都出现的克制关系 162 对，其中 **158 对指数完全一致**；4 对差异来自李信形态重复；
- `元流之子...` 用页面 role 解析到具体形态；JSONL 里 10 条只写“元流之子”的克制行，构建矩阵时用该行 role 映射到对应形态。

---

## 2. 特征

三个矩阵（124×124）：

1. **counter**：`C[a,b] = index(a 克制 b) - index(b 克制 a)`，有向；
2. **duo**：双排指数，对称；
3. **trio**：三排 pair 指数，对称。

非零元素标准化到单位标准差，裁剪到 `[-3,3]`。

对一次 Pick：

```text
score(candidate) =
    mean(C[candidate, 对方已选])
  + w_duo * mean(D[candidate, 己方已选])
```

对二轮 Ban：

```text
score(candidate) =
    mean(C[candidate, 己方已选])     #  ban 掉能克制我方的英雄
  + w_duo * mean(D[candidate, 对方已选])  #  ban 掉和对方组合强的英雄
```

只加在 Pick1/Pick2 和二轮 Ban；一轮 Ban 没有已选英雄，先验为 0。

---

## 3. 10 月留出

模型：v12 rolling（训练截止 2026-09-30，10 月 165 局 / 3,300 决策）。
先验参数在 **9 月** 上调，10 月只评估一次。

| 方案 | Top-1 | Top-3 | Log loss |
|---|---:|---:|---:|
| v12 base | 24.97% | 43.18% | 3.0325 |
| + Pick 先验 | 25.00% | 43.48% | 3.0266 |
| + Ban2 先验 | 24.85% | 43.61% | 3.0291 |
| **+ Pick + Ban2** | **24.88%** | **43.91%** | **3.0232** |

分阶段（组合先验）：

| 阶段 | base Top-3 | after Top-3 |
|---|---:|---:|
| Pick1 | 43.33% | **44.14%** |
| Pick2 | 35.30% | **35.61%** |
| Ban2 | 32.22% | **33.64%** |

配对 bootstrap（组合 − base，Top-3）：

```text
+0.73pp, 95% CI [0.09, 1.36]
```

Top-1 略降（24.97% → 24.88%），所以这是 **Top-3 覆盖** 的增益，不是 Top-1 命中增益。

### 3.1 随机对照

把 124 个英雄标签随机置换 30 次，保持边数和指数分布不变，用同一组超参：

| 指标 | 值 |
|---|---:|
| 真实 ΔTop-3 | **+0.73pp** |
| 置换均值 | -0.23pp |
| 置换 95% 区间 | [-1.05, +0.46] |
| 真实值百分位 | **100%**（30/30 次置换都低于真实值） |

说明增益不是“随便加一个先验”带来的，关系结构本身有信号。

### 3.2 Forward tests

**2026-11-07 TTG 4:0 LGD，4 局 / 80 决策**（v12 full；关系快照包含 11-07，不算干净）：

| 方案 | Top-1 | Top-3 | Log loss |
|---|---:|---:|---:|
| base | 22.50% | 40.00% | 3.2256 |
| + 关系先验 | **23.75%** | 40.00% | **3.2162** |

**2026-11-08 TTG 0:2 WB，2 局 / 40 决策**（干净，关系快照 11-07）：

| 方案 | Top-1 | Top-3 | Log loss |
|---|---:|---:|---:|
| v9 | **15.00%** | **30.00%** | 3.5790 |
| v12 full | 10.00% | 25.00% | 3.5719 |
| v12 + 关系先验 | 10.00% | 25.00% | **3.5637** |

两场合计 **120 决策**：

| 模型 | Top-3 |
|---|---:|
| v9 | **40.83%** |
| v12 full | 35.00% |
| v12 + 关系先验 | 35.00% |

结论：

- 关系先验在干净 forward 上 **Top-3 没有提升**，只有 log loss 略好；
- v12 连续两场低于 v9，10 月优势没有复现；
- 120 决策仍小，但默认 v12 的风险在上升；页面应保留 v9 对照，下一场仍低于 v9 就考虑回滚默认模型。

---

## 4. 胜负模型辅助验证

把 8 个关系特征（双方双排/三排均值、差值、双向克制均值）加到
`train_outcome_full` 的线性模型：

| 特征 | AUC | Log loss |
|---|---:|---:|
| base | 0.6110 | 0.6770 |
| base + relation | **0.6144** | **0.6768** |
| relation only | 0.5304 | 0.6972 |

方向为正，但增量很小；关系数据更适合做 **draft 先验/解释**，不是独立胜负模型。

---

## 4.1 与 91m 逐日 meta 联合

把关系先验和 91m 逐日 meta 同时加到 v12：关系权重沿用 9 月最优
（pick `w_duo=0.5, w_trio=0`；ban `w_duo=1.0`），联合调 `rel_alpha/meta_alpha`。

| 方案（2026-10，3,300 决策） | Top-1 | Top-3 | Log loss |
|---|---:|---:|---:|
| v12 base | 24.97% | 43.18% | 3.0325 |
| v12 + 关系 | 24.88% | 43.91% | 3.0232 |
| v12 + 91m meta | 25.21% | 44.45% | 3.0260 |
| **v12 + 关系 + 91m meta** | **25.27%** | **44.85%** | **3.0107** |

联合最优：`rel_alpha=0.16`（pick）/ `0.08`（ban2），`meta_alpha=0.40`。  
配对 bootstrap：**+1.67pp Top-3，95% CI [0.91, 2.42]**，不跨 0。

2026-11-08 干净 forward（6 局 / 120 决策）：

| 模型 | Top-1 | Top-3 | Log loss |
|---|---:|---:|---:|
| v9 | 18.33% | 39.17% | 3.4396 |
| v12 | 24.17% | 39.17% | 3.7655 |
| v12 + 关系 | 25.00% | 39.17% | 3.7612 |
| v12 + meta | 22.50% | 40.00% | 3.7530 |
| v12 + 关系 + meta | 22.50% | 40.00% | **3.7490** |

forward 上联合只比 meta 好一点，Top-3 没有继续提升；120 决策不足以确认。  
因此 **联合先验作为当前最强可选配置**，不写成稳定默认。

---

## 5. 边界

- 关系页是 **2026-11-07 当前快照**，包含 10 月对局；10 月评估是开发验证，不是严格 point-in-time 留出。
- v12 模型权重仍然是 9/30 截止的 rolling checkpoint，但关系先验本身有未来信息。
- 增益只有 +0.73pp Top-3，且 Top-1 不升；不能据此说 agent 已经“明显更强”。
- 默认页面/默认 agent **没有启用**关系先验。`score_today_match.py` 提供可选
  `--relations`，用于未来比赛 forward test。
- 已做 1 场干净 forward（2026-11-08，40 决策）：Top-3 与 base 相同，log loss 略好；还需要 2–3 场。
- v12 在 2026-11-08 的 6 局 forward 上 Top-1/Top-3 已不低于 v9，但 log loss 更高；单场 120 决策仍不足以改默认。
- 关系 + 91m meta 在 10 月中等样本上 +1.67pp Top-3（CI 不跨 0），是目前最强可选配置；forward 尚未复现同样幅度。

---

## 6. 复现

```bash
# 1) 抓 App 页面（需要 模拟器里已登录的本人账号）
python scripts/scrape_camp_hero_relations_ui.py \
  --sleep 0.2 --initial-wait 3 --load-timeout 10 \
  --out data/processed/camp_hero_relations_ui.jsonl

# 2) 构建矩阵
python scripts/build_camp_relation_features.py

# 3) 9 月调参 / 10 月评估 + 30 次置换对照
python scripts/evaluate_camp_relation_prior.py \
  --control-shuffles 30 --out reports/camp_relation_prior.json

# 4) 单场 forward test（可选先验）
python scripts/score_today_match.py \
  --match-json <match.json> \
  --raw-games <raw.jsonl> \
  --model-dir runs/agent_kpl_v12_full \
  --relations data/processed/camp_hero_relations_ui.npz \
  --out reports/today_match_v12_rel.json

# 5) 页面可选开启（默认不启用）
python scripts/draft_server.py --port 8787 \
  --raw-games <raw.jsonl> \
  --patch-descriptors data/processed/patch_descriptors.npz \
  --relations data/processed/camp_hero_relations_ui.npz
```

产物：

```text
data/processed/camp_hero_relations_ui.jsonl
data/processed/camp_hero_relations_ui.npz
reports/camp_relation_prior.json
reports/camp_hero_relations_ui_matrices.json
```
