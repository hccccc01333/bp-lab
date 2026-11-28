# K甲（KGL）官方数据源审计

> 目的：确认 K甲/全国大赛是否有可直接用于序列 BP 训练的数据。  
> 结论先行：**官网找到了，但官方只给比分、首发和视频，没有逐局 Ban/Pick 顺序、Ban 位和 Fearless 英雄池。K甲不能作为 BC/ranking 训练集。**

审计日期：2026-11-08

---

## 1. 官方入口

| 内容 | URL |
|---|---|
| K甲官网 | `https://pvp.qq.com/match/kgl/index.html` |
| K甲赛事数据页 | `https://pvp.qq.com/match/kgl/data.html` |
| 官方赛程/战队/选手 API | `https://tga-openapi.tga.qq.com/web/tgabank/` |

官网页面由 `pvp.qq.com/match/kgl/js/` 下的 `api.js`、`config-data.js`、`render-data.js` 驱动。`api.js` 里直接写了 TGA OpenAPI 的调用方式，不需要登录、不需要签名。

---

## 2. 官方 API 能给什么

### 2.1 赛程与比分

```text
GET https://tga-openapi.tga.qq.com/web/tgabank/getSchedules?seasonid=KGL2026S2&is_people=1
```

返回每场 BO5/BO7 的：

- `scheduleid`、`match_time`、`stage/stage_name`（常规赛/季后赛/决赛）
- 主客队 `host_id/guest_id`、队名、比分 `host_score/guest_score`
- `bo_total`、`match_state`
- 解说/嘉宾名单、腾讯视频回放链接

实测 2026 赛季：

| 赛季 | 场次 | 局数（按比分汇总） | 时间范围 |
|---|---:|---:|---|
| KGL2026S1 春季赛 | 142 | 587 | 2026-01-17 → 2026-04-12 |
| KGL2026S2 夏季赛 | 142 | 574 | 2026-06-22 → 2026-09-13 |
| **合计** | **284** | **1,161** | 2026 全年 |

字段里 **没有** `ban`、`pick`、`hero`、`bp` 任何一项。

### 2.2 单场局列表

```text
GET https://tga-openapi.tga.qq.com/web/tgabank/getMatchItems?scheduleid=KGL2026S2M12W1D1
```

返回每局：

- `match_played`：第几局
- `match_item_result`：胜方（1/2）
- `record_url`：腾讯视频回放

**只有胜负和视频，没有英雄。**

### 2.3 首发名单

```text
GET https://tga-openapi.tga.qq.com/web/tgabank/getPlayerFirstList?scheduleid=...
```

返回每场 10 名首发：

- `playernickname`、`playernick`、`playerid`
- `teamid`、`position`（1–5）
- `zhuke_flag`（主/客）

这是**单场首发**，不是逐局阵容，也没有选手本局使用的英雄。

### 2.4 战队/选手/英雄聚合数据

`data.html` 的“赛事数据”是静态 JS，不在 API 里：

```text
https://pvp.qq.com/match/kgl/js/config-matchdata_KGL2026S1.js
```

2026 春季赛文件包含：

| 表 | 行数 | 字段 |
|---|---:|---|
| 战队数据 | 12 队 | 场次、胜率、局数、KDA、分均伤害/经济/承伤等 |
| 选手数据 | 89 人 | 出场局数、胜率、KDA、分均输出/经济/承伤等 |
| 英雄数据 | 97 个英雄 | **出场局数、胜率**、平均时长、分均输出/经济/承伤、KDA 等 |
| 选手-英雄 | 1,061 行 | 选手 × 英雄的出场次数、胜率、KDA、分均数据 |

关键缺口：

- 英雄表只有 `games_played` 和 `win_rate`，**没有 Ban 次数、Ban 率、Pick 率**；
- 选手-英雄表只有 `use_times`，**没有逐局 BP 顺序**；
- `data.html` 的赛季下拉只到 **KGL2026S1**，2026 夏季赛的数据文件 `config-matchdata_KGL2026S2.js` 返回 404，官方还没发布 S2 聚合页。

---

## 3. 为什么不能直接训练

当前 `SeqDraftPolicy` 的标签是逐手动作序列：

```text
B R B R  →  B R R B B R  →  R B R B R B  →  R B B R
```

每条样本需要：

1. 当前局已 Ban/Pick 的英雄；
2. 当前行动方和动作类型；
3. 合法英雄池（含 Fearless 已用池）；
4. 教练实际选择的英雄。

K甲官方数据只能提供：

- 这场比赛谁赢了；
- 每局谁赢了；
- 双方首发是谁；
- 赛后英雄/选手聚合统计。

它**不能提供**第 1–4 项中的任何一项。因此：

- 不能生成 `SeqSample`；
- 不能做 BC；
- 不能做 hard-negative ranking；
- 不能做 PPO 的 draft 轨迹；
- 最多只能做英雄级 meta 先验，但只有出场/胜率，没有 Ban，且 587 局的 97 英雄分布很稀疏。

---

## 4. 检查过的其他入口

| 入口 | 结果 |
|---|---|
| KPL 官方 `leaguesite/leagues/open` | 33 个联赛，只有 KPL/世界冠军杯/冬季冠军杯/挑战者杯，**没有 K甲/全国大赛** |
| 王者营地 `赛事` segment 的 `eventList` | 只有 4 个：2026 年度总决赛、KPL 夏季赛、挑战者杯、KPL 春季赛，**没有 K甲** |
| 玩加电竞 KOG 赛事页 | 只有 KPL/挑战者杯，没有 K甲 |
| `kgl.qq.com` / `ncompetition.qq.com` | 无可用站点/证书错误 |
| 搜索引擎 | 只能找到官网、微博、直播平台；没有结构化 BP 数据站 |
| KGL 官方微博 | 个别战队/官方账号会发单局 BP 文案，但覆盖不完整、格式不统一，不能当全量训练集 |

---

## 5. 结论与建议

1. **K甲官网已确认，但不能补 BP 序列训练数据。** 不要把它写进 `train_bc_seq.py` 的数据管线。
2. 当前次级联赛数据仍然只有 **挑战者杯 576 局 / 16.6%**；此前实验已证明这个比例最好：
   - 0%（KPL-only）：10 月 Top-3 41.85%
   - **16.6%（当前）：42.91%**
   - 33%（挑战者杯 2×）：40.82%
3. 如果一定要用 K甲，只有两条路：
   - **视频重建**：从 `record_url` 的 BP 阶段做 OCR/模板匹配，先做 5–10 局试点，评估英雄识别准确率和人工校对成本；1,161 局全量成本很高，且需要处理 BP 界面版本变化；
   - **官方/联盟数据导出**：向赛事方要逐局 BP 数据；公开接口没有。
4. 在拿到逐局 BP 之前，K甲的聚合英雄数据不建议接入模型：只有出场/胜率、没有 Ban，且与 KPL 版本/强度分布不同，大概率是噪声先验。

---

## 6. 复现

```bash
# 赛程
curl "https://tga-openapi.tga.qq.com/web/tgabank/getSchedules?seasonid=KGL2026S2&is_people=1"

# 单场局列表（只有胜负 + 视频）
curl "https://tga-openapi.tga.qq.com/web/tgabank/getMatchItems?scheduleid=KGL2026S2M12W1D1"

# 首发
curl "https://tga-openapi.tga.qq.com/web/tgabank/getPlayerFirstList?scheduleid=KGL2026S2M12W1D1"

# 2026 春季赛聚合数据（英雄表无 Ban）
curl "https://pvp.qq.com/match/kgl/js/config-matchdata_KGL2026S1.js"
```

---

## 7. 边界

- 只读取公开页面和公开 API，没有登录、签名绕过或 App 伪装。
- 不保存选手昵称/ID 到训练数据；本文只记录聚合字段。
- K甲 2026 S2 的聚合数据页官方尚未发布；即使发布，按现行表结构仍然没有逐局 BP。
