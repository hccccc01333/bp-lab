# 大盘数据：王者营地公开 H5 接口

> 2026-11-05 更新：已找到并接入 **王者营地英雄热度榜公开 H5 接口**。  
> 公开 H5 暴露 **所有段位 / 巅峰赛1350+ / 顶端排位 / 赛事**，但没有精确的 **2000-2500 巅峰赛** 分段。  
> 项目用 **赛事 segment** 作为 KPL 外部先验/校验；用 **巅峰赛1350+ / 顶端排位** 作为大盘高手代理，并在报告中明确标注口径差异。

---

## 1. 已接入的公开接口

```
POST https://kohcamp.qq.com/gametoolbox/hero/getsharepagedetailranklistbyid
Content-Type: application/json
Origin: https://camp.qq.com
Referer: https://camp.qq.com/h5/webdist/hero-rank/index.html?ranktype=0

{
  "rankId": 0,
  "position": 0,
  "segment": 3,
  "eId": null,
  "h5Get": 1
}
```

- 来源页面：`https://camp.qq.com/h5/webdist/hero-rank/index.html?ranktype=0`
- 该接口是**公开分享页**接口，不需要登录 token。
- 需要登录态的 `getdetailranklistbyid` 返回 `-30314 登录态参数不全`，本项目**不调用、不绕过**。

### 参数

| 参数 | 取值 | 说明 |
|---|---|---|
| `segment` | 1 / 3 / 4 / 5 | 1=所有段位，3=巅峰赛1350+，4=顶端排位，5=赛事 |
| `position` | 0..5 | 0=全部分路，1=对抗路，2=中路，3=发育路，4=游走，5=打野 |
| `rankId` | 0 / 1 | 0=热度/综合榜；1=另一组榜单（胜率/出场/Ban 相关） |
| `eId` | null / 赛事 id | segment=5 时过滤赛事，如 `20260004` |
| `h5Get` | 1 | 固定 |

### 返回字段

| 字段 | 含义 |
|---|---|
| `heroInfo.heroId/heroName/heroIcon/heroCareer` | 英雄 id/名称/图标/职业（法师、射手…） |
| `winRate` | 胜率 |
| `showRate` | 登场率 |
| `banRate` | Ban 率 |
| `tRank` | 梯度（T0/T1/T2…） |
| `filter.branchFilter` | 分路列表（对应对抗路/中路/发育路/游走/打野） |
| `filter.tabFilter` | 段位列表（所有段位/巅峰赛1350+/顶端排位/赛事） |
| `filter.eventList` | 赛事 id/名称（segment=5） |
| `updateTime` | 数据更新时间（如 `20261104`） |

### 限制

1. **每次只返回 Top 10**，不是全量英雄榜；同一英雄可能通过不同 `position`/`rankId`/`segment` 重复出现。
2. **公开 H5 没有 2000-2500 精确分段**；只有 1350+、顶端排位。2000-2500 需要营地 App 的登录态/私有接口，本项目不做未授权抓取。
3. 赛事 segment 的 `pick`/`ban` 字段是场次计数，不是比率；比率用 `showRate`/`banRate`。

---

## 2. 抓取与构建

```bash
# 基础大盘：所有段位 / 巅峰赛1350+ / 顶端排位，6 个分路
python scripts/scrape_dapan.py \
  --segments 1 3 4 --positions 0 1 2 3 4 5 \
  --rank-ids 0 1 --no-events --sleep 0.4

# 一键更新：抓取 + 重建先验 + 漂移 + 校验
python scripts/update_dapan.py --sleep 0.4

# 快照对比（漂移）
python scripts/dapan_drift.py --old data/processed/dapan_prior_20261105.parquet   --new data/processed/dapan_prior.parquet

# 赛事数据（按 eId 拉 2026 四项赛事；合并到同一快照）
python scripts/scrape_dapan.py \
  --segments 5 --positions 0 1 2 3 4 5 \
  --rank-ids 0 1 --sleep 0.4

# 构建英雄级先验
python scripts/build_dapan_prior.py

# 与 KPL 归档交叉验证
python scripts/validate_dapan.py
```

产物：

- `data/external/dapan/camp_hero_rank_<date>.csv/.parquet`：原始榜单行
- `data/processed/dapan_prior.parquet/.csv`：英雄级先验
- `reports/dapan_coverage.json`：覆盖率
- `reports/dapan_validation.json`：与 KPL 的相关性
- `reports/dapan_match_events.csv`：赛事明细

### 当前快照（2026-11-06 抓取；API 更新 2026-11-04/05）

| 项 | 值 |
|---|---:|
| 原始不重复英雄 | 94 |
| 先验英雄 | 94 |
| 模拟器英雄池 | 124 |
| 池内覆盖 | **87 / 124** |
| 所有段位 Top 列表英雄 | 74 |
| 巅峰赛1350+ Top 列表英雄 | 68 |
| 顶端排位 Top 列表英雄 | 72 |
| 赛事 Top 列表英雄 | 43 |

覆盖率来自榜单头部，**不是全量**；未覆盖英雄在消费端回退到 KPL 历史频率。

---

## 3. 与 KPL 的交叉验证

### 3.1 赛事 segment（2026 年度总决赛，`eId=20260004`）

营地赛事数据 vs 我们 KPL 同赛事归档（league `20260004`，43 个交集英雄）：

| 指标 | Spearman | Pearson |
|---|---:|---:|
| Pick 率 | **0.981** | 0.988 |
| Ban 率 | **0.986** | 0.997 |
| 胜率 | **0.769** | 0.737 |

→ 营地赛事数据与 KPL 归档高度一致，可作为**独立的外部先验/校验**。

### 3.2 巅峰赛1350+ vs KPL 2025–26

| 指标 | Spearman | Pearson |
|---|---:|---:|
| Pick 率 | **-0.007** | -0.073 |
| Ban 率 | 0.153 | 0.297 |
| 胜率 | -0.131 | -0.062 |

→ **排位高手 meta 与职业 BP meta 几乎不相关**。直接拿 1350+ 排位数据当 KPL 先验会引入错误信号；只有 Ban 率有弱相关。

### 3.3 快照间漂移（2026-11-05 → 2026-11-06）

| 段位 | Pick Spearman | Ban Spearman | 胜率 Spearman |
|---|---:|---:|---:|
| 所有段位 | 0.9993 | 1.0000 | 0.9979 |
| 巅峰赛1350+ | 0.9754 | 0.9734 | 0.9552 |
| 顶端排位 | 0.9899 | 0.9662 | 0.9868 |
| 赛事 | 0.9988 | 0.9987 | 0.9228 |

一天内头部 meta 基本稳定；赛事胜率波动最大（0.923），说明赛事样本小、更新快。  
持续抓取时应按**周**看漂移，而不是按天过度解读。

### 3.4 结论

- **赛事 segment**：可靠的 KPL 外部先验，适合作为 `--dapan-segment match`。
- **巅峰赛/顶端排位**：可用于大盘对照实验，但不建议默认混入 KPL 策略；`--dapan-segment peak/top` 需显式开启。
- 精确的 **2000-2500** 可能比 1350+ 更接近职业 meta，但公开 H5 不提供；需要合规的营地授权数据。

---

## 4. 在 RL 中使用

```bash
python scripts/train_rl.py \
  ... \
  --dapan data/processed/dapan_prior.parquet \
  --dapan-segment match \
  --dapan-weight 0.4
```

- `HeroTable`：用大盘/赛事 pick/ban 率混合历史 KPL 频率，作为策略的 meta 先验。
- `HeroValueModel`：用赛事/大盘 win/pick/ban 率混合 KPL 的 draft value。
- `--dapan-segment match`：KPL 对齐；`peak`/`top`：大盘实验。
- `--dapan-weight 0`：完全回退 KPL-only。
- 评估时使用相同的 `--dapan` 参数，保证策略观测分布一致。

---

## 5. 合规

- 只调用公开 H5 分享接口，不绕过登录、不伪造 token。
- 请求频率约 0.4–0.6s/次，单轮 <150 次；不并发轰炸。
- 保存来源、抓取时间、API 更新时间与口径；不重新分发原始数据。
- 第三方页面/App 私有接口未使用；如需 2000-2500，请先确认授权与服务条款。

---

## 6. 玩家对局 / BP（需要登录态）

公开 H5 只提供英雄榜单；玩家战绩/对局详情接口需要王者营地登录 token：

- `POST https://kohcamp.qq.com/game/morebattlelist`
- `POST https://kohcamp.qq.com/gametoolbox/hero/record/pagedetails`

无 token 实测返回 `-30314 登录态参数不全`。本项目不绕过登录、不保存 token。  
抓取器：[scripts/scrape_camp_player.py](../scripts/scrape_camp_player.py)  
说明：[docs/camp_player_scraping.md](camp_player_scraping.md)

> 2000–2500 巅峰赛 5v5 的 BP 顺序与 KPL 相同；拿到授权数据后可构建 `player_bp` 数据集，用于离线/自博弈训练。
