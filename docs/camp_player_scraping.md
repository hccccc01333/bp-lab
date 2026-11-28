# 王者营地玩家对局 / BP 数据（需要登录态）

> 目标：抓取 **2000–2500 巅峰赛 5v5** 的对局详情，提取与 KPL 相同顺序的 BP 流程。  
> 结论先行：**玩家战绩/对局详情接口需要王者营地登录 token**；公开 H5 只提供英雄榜单，不提供玩家战绩。  
> 本项目不绕过登录、不保存 token；脚本从环境变量读取，由账号本人在本地运行。

**2026-11 状态**：已到 **2,166 局 / 973 名玩家**（去重后 2,044 局完整 20 手 BP），目标 2,000+ 已达成。
draft→胜负迁移 KPL 10 月 AUC 仅 **0.493**，不能替代 KPL value 模型；详见 [camp_data_audit.md](camp_data_audit.md) 2.10。

---

## 1. 已确认的接口

### 1.1 公开英雄榜单（无需登录）

```
POST https://kohcamp.qq.com/gametoolbox/hero/getsharepagedetailranklistbyid
```

已接入，见 [data_sources.md](data_sources.md)。

### 1.2 玩家战绩列表（需要登录态）

```
POST https://kohcamp.qq.com/game/morebattlelist
Content-Type: application/json
User-Agent: okhttp/4.9.1
Origin: https://camp.qq.com

{
  "apiVersion": 4,
  "option": 0,
  "friendUserId": "<目标玩家 Camp userId>",
  "friendRoleId": "<目标玩家 game roleId>",
  "lastTime": 0
}
```

- 请求头还需要：`token`、`userId`、`gameRoleId`、`gameOpenId`、`openId`、
  `gameId=20001`、`gameAreaId`、`gameServerId`、`cChannelId`、`cGameId` 等。
- 响应：`data.list`、`data.lastTime`、`data.hasMore`；翻页把 `lastTime` 带回。
- 列表字段示例：`killcnt`、`deadcnt`、`assistcnt`、`desc`、`heroId`、`gameresult`、
  `heroIcon`、`mapName`、`roleJobName`、`stars`。
- 列表项通常还带 `gameSeq` / `gameSvrId` / `relaySvrId`（或 `gameSvr`/`relaySvr`），
  用于打开对局详情。

### 1.3 英雄维度战绩列表（需要登录态）

```
POST https://kohcamp.qq.com/gametoolbox/hero/record/pagedetails
{
  "heroid": 525,
  "toOpenid": "<目标玩家 openid>",
  "lastTime": "",
  "roleId": "<目标玩家 roleId>",
  "h5Get": 1
}
```

- 响应：`data.zjList`；每页 5 条；`dteventtime` 用于下一页 `lastTime`。
- 适合按英雄筛选，但同样需要登录态。

### 1.4 对局详情 / BP（需要登录态）

普通 5v5 详情接口不是 KPL 的 `kplbattleanalyze`，而是：

```http
POST https://kohcamp.qq.com/game/battledetail
Content-Type: application/json

{
  "recommendPrivacy": 0,
  "gameSvr": "<列表项 gameSvrId>",
  "gameSeq": "<列表项 gameSeq>",
  "targetRoleId": "<目标玩家 roleId>",
  "relaySvr": "<列表项 relaySvrId>",
  "battleType": <列表项 battleType>
}
```

BP 字段（来自 GitHub 项目 `cchanlan/GloryOfKings-Plugin` 的实测解析）：

- `data.redTeam.pickHeros[]` / `data.redTeam.banHeros[]`
- `data.blueTeam.pickHeros[]` / `data.blueTeam.banHeros[]`
- 数组顺序保留为阶段内顺序；`banHeros` 可能有 5 个而 `banCnt=3`，**不要用 `banCnt` 截断**。
- 娱乐模式没有 BP 时 `banHeros` 为空数组。
- 对局详情还有 `redRoles[]` / `blueRoles[]`（玩家/英雄/分路/KDA），
  `basicInfo.roleId` / `playerId` 可用于扩展爬取。

### 1.5 2000–2500 玩家发现：巅峰榜

```http
POST https://kohcamp.qq.com/game/getpeakranklist
{
  "cSystem": "android",
  "h5Get": 1,
  "roleId": "<你的 roleId>",
  "areaType": 1,
  "page": 1,
  "pageSize": 500,
  "branchType": 7,
  "rankDateType": 0
}
```

| 字段 | 取值 |
|---|---|
| `areaType` | 1=QQ安卓 2=QQ苹果 3=微信安卓 4=微信苹果 |
| `branchType` | 1=对抗路 2=中路 3=发育路 4=打野 5=游走 6=全能 7=总榜 |
| `rankDateType` | 0=今日实时；非 0=昨日快照 |
| `pageSize` | 封顶 500，一次拿满 |

响应 `rankList[]` 有 `rankNo`、`rankScore`、`nickname`、`gradeLevel`、`areaId`、`isTopPlayer` 等，
但**没有 `roleId`/`userId`**；需要用昵称搜索/资料/角色列表接口再解析角色。
该接口走 H5 签名认证（`sig` / `msdkEncodeParam` / ...），需要一次抓包 header，**不是公开 H5**。
参考实现：[dxawdc/honor-of-kings-companion-api](https://github.com/dxawdc/honor-of-kings-companion-api)。

### 1.6 GitHub 参考项目

| 项目 | 可参考的内容 |
|---|---|
| [wanruu/HOK-crawler](https://github.com/wanruu/HOK-crawler) | 最小 `morebattlelist` + `battledetail` 请求；抓包 header；无 BP 解析 |
| [Raysance/GloryBond](https://github.com/Raysance/GloryBond) | 完整 API client、`battledetail`、`getpeakranklist`、加密参数 |
| [lizupingsama/Honor-of-Kings-Match-Dashboard](https://github.com/lizupingsama/Honor-of-Kings-Match-Dashboard) | 自托管看板；微信扫码登录自己的营地账号；`morebattlelist`/`battledetail` |
| [dxawdc/honor-of-kings-companion-api](https://github.com/dxawdc/honor-of-kings-companion-api) | 巅峰榜 `getpeakranklist` 参数/响应；2000–2500 玩家发现 |
| [cchanlan/GloryOfKings-Plugin](https://github.com/cchanlan/GloryOfKings-Plugin) | `battledetail` 的 `pickHeros`/`banHeros` BP 字段实测解析 |
| [qsc20001102/astrbot_plugin_gok](https://github.com/qsc20001102/astrbot_plugin_gok) | 营地 API 参考、ID/鉴权约定、`battledetail` 字段 |
| [wzhu22750-lang/KPL](https://github.com/wzhu22750-lang/KPL) / [Kloping/wzyd-view](https://github.com/Kloping/wzyd-view) | 加密/解密研究；**本项目不使用其绕过方案** |

> 只阅读这些项目作为接口/字段参考；不执行其代码，不使用伪装客户端或绕过登录态的方案。

## 2. 鉴权结论（实测）

不带 token 请求：

```json
{"returnCode":"-30314","returnMsg":"登录态参数不全"}
```

`morebattlelist`、`hero/record/pagedetails`、`hero/record/historydetails`
均返回该错误。  
**因此本项目不会在无授权情况下抓取玩家战绩，也不会保存/回显 token。**

---

## 3. 本地运行方式

### 3.1 设置环境变量（不要把 token 贴在聊天/仓库）

```bash
set CAMP_TOKEN=...
set CAMP_USER_ID=...
set CAMP_ROLE_ID=...
set CAMP_GAME_OPEN_ID=...
set CAMP_OPEN_ID=...
set CAMP_AREA_ID=1
set CAMP_GAME_SERVER_ID=1283
```

### 3.2 目标玩家

需要 2000–2500 巅峰赛玩家的：

- `friendUserId`（营地 userId）
- `friendRoleId`（游戏 roleId）
- 或英雄战绩接口的 `friendOpenId`

这些可以从营地玩家主页/分享链接里获得。

### 3.2b 用本地 auth 文件（推荐，避免环境变量泄露）

如果第三方工具是**用你自己的账号正常登录**并导出请求头/token，可以把导出的 JSON 放在本地
（例如 `.secrets/camp_auth.json`，已在 `.gitignore`），脚本从文件读取：

```bash
python scripts/scrape_camp_player.py   --friend-user-id <uid> --friend-role-id <roleId>   --auth-file .secrets/camp_auth.json   --max-pages 3 --fetch-details 5
```

文件格式可以是扁平对象，或 `{"headers": {...}}`；支持键：
`token`、`userId`、`roleId`、`gameOpenId`、`openId`、`areaId`、`gameServerId`、`cChannelId`、`tinkerId`。

**边界**：如果 GitHub 项目是“伪装客户端 / 绕过登录态 / 伪造他人身份”，本项目**不使用、不实现**。
只接受：

- 账号本人正常登录后导出的 token/headers；
- 公开分享链接（未隐藏战绩）；
- 脱敏响应样本（只保留字段名和少量示例）。

不抓取隐藏战绩，不批量抓取他人，不把 token 写入日志/仓库。

### 3.3 运行

```bash
# 战绩列表 + 前 5 局详情/BP
python scripts/scrape_camp_player.py \
  --friend-user-id <uid> --friend-role-id <roleId> \
  --max-pages 3 --fetch-details 5 \
  --out-dir data/external/camp_player

# 或按英雄查
python scripts/scrape_camp_player.py --mode hero-record \
  --hero-id 525 --friend-open-id <openid> --friend-role-id <roleId> \
  --fetch-details 5
```

脚本会：

1. 打印第一页响应结构和第一项字段（不打印 token）；
2. 保存原始 `battle_list_*.json`；
3. 尝试普通对局详情接口，保存 `battle_detail_*.json`；
4. 若识别到 BP 字段，输出 `bp.csv`；
5. 失败时打印返回码/字段名，便于扩展解析器。

---

## 4. 合规与隐私

- 只查询**未隐藏战绩**的玩家；遇到“角色战绩被隐藏无法查看”立即停止。
- 低频串行请求（默认 1s/次），不并发、不批量轰炸。
- 不保存 token；不提交原始玩家数据到公开仓库（`data/external/camp_player/` 已 gitignore）。
- 不使用非公开/破解接口；不绕过登录态。
- 仅用于研究/个人项目；对外展示时聚合，不暴露玩家身份。

---

## 5. 拿到数据后的验证

1. 检查 2000–2500 5v5 的 BP 顺序是否与 KPL 5-Ban 模板一致：
   `B R B R` → `B R R B B R` → `R B R B R B` → `R B B R`。
2. 若一致，构建 `player_bp` 数据集：
   - `battle_id`、`game_seq/game_svr/relay_svr`、10 个 Pick、10 个 Ban、BP 顺序；
   - 双方胜者/阵营/位置；
   - 玩家/对局脱敏 ID。
3. 与 KPL 数据做分布对照：
   - 英雄 pick/ban 率；
   - BP 顺序合法性；
   - 全局 BP（同队跨局）是否适用（排位 5v5 可能不是 BO 系列，需确认）。
4. 作为离线数据/行为先验/模拟器校准集接入 RL。

---

## 6. 已验证的 2000–2500 数据（2026-11-05）

### 6.1 登录与角色

- 微信扫码登录成功（官方 SDK 二维码 + 营地换票）。
- 登录响应未带 `gameRoleId/gameOpenId`；通过 `POST https://ssl.kohsocialapp.qq.com:10001/game/allrolelistv3`
  取角色列表，补全：
  - `roleId`、`gameOpenId`（role.openid）、`openId`（role.uin）、`gameServerId`、`areaId`。
- `morebattlelist` 校验：`returnCode=0`；主角色近期 0 场。

### 6.2 巅峰榜与目标选择

- `POST https://kohcamp.qq.com/game/getpeakranklist` 在当前登录态下可用。
- 参数：`areaType=3`（微信安卓）、`branchType=7`（总榜）、`pageSize=500`、`rankDateType=0`。
- 返回 500 人，`rankScore` 2293–2431；字段含 `roleId/userId/openid/nickname/gamePlayerName`。
- 已保存：`data/external/camp_peak/peak_3_7_*.json/.csv`（本地，含玩家 ID，已 gitignore）。

### 6.3 BP 解析结果

从 167 名 2000–2500 玩家抓取到 **306 局完整 BP**：

| 项 | 值 |
|---|---:|
| 完整对局 | 306 |
| 玩家 | 167 |
| 唯一英雄 | 131 |
| 每局 | 20 个唯一英雄：5 Pick + 5 Ban / 队 |
| 阶段计数 | ban1=6, pick1=6, ban2=4, pick2=4 |
| 校验失败 | 0 |
| 动作行数 | 6120 |
| 巅峰分范围 | 2265–2431（newMasterMatchScore） |

**BP 模板（实测）**：

```
Ban1:  B R B R B R      (3 Ban/队)
Pick1: B R R B B R
Ban2:  R B R B          (2 Ban/队)
Pick2: R B B R
```

与 KPL 5-Ban 的 **2+3** 不同：2000–2500 5v5 是 **3+2**；Pick 顺序相同（1-2-2-1 / 1-2-1）。
环境已加入 `sequence_template="ranked_5"`，可复现该模板。

### 6.4 数据质量与口径

- `banCnt=3` 是**第一 Ban 阶段**的数量，不是总 Ban 数；`banHeros` 通常 5 个，不要用 `banCnt` 截断。
- `stars` 是荣耀星数，不是巅峰分；筛选 2000–2500 用 **`newMasterMatchScore`（最新）**，缺失时回退 `oldMasterMatchScore`。
- 部分玩家隐藏战绩：`morebattlelist` 返回 `list=0` / `invisible=true`，跳过。
- 部分对局 Ban 列表不完整（如红队 3、蓝队 5）：用 `--complete-only` 过滤。
- 公开分享页只返回 Top 10；玩家战绩/详情必须登录，且只查未隐藏记录。

### 6.5 产物

- 原始：`data/external/camp_player/<userId>/battle_list_*.json`、`battle_detail_*.json`、`bp.csv`
- 归一化：`data/processed/player_bp_peak.parquet` / `.csv`
- 校验：`reports/player_bp_validation.json`
- 抓取器：`scripts/scrape_camp_player.py`、`scripts/scrape_camp_peak.py`
- 构建器：`scripts/build_player_bp_dataset.py`

### 6.6 P0：102 局 BC 结果

- 按玩家切分：134 训练 / 33 验证；244 / 62 局；模板校验 306/306 匹配 `ranked_5`。
- BC：Top-1 **14.3%**、Top-3 **32.6%**、log loss **3.47**、MRR **0.285**（best epoch 55）。
- 频率先验：Top-1 13.1%、Top-3 29.4%、log loss 3.68。
- Meta 先验：Top-1 11.7%、Top-3 29.4%、log loss 4.39。
- Random：Top-1 0.8%、Top-3 2.5%。
- 英雄率分半相关：Pick **0.865**、Ban **0.909**（n=87）。
- 对比 102 局：Top-1 10.8%→14.3%，Pick 分半相关 0.59→0.865。
- 结论：**306 局可以作为 ranked BC 先验/对手；但仍不是强策略（Top-1 14%），结果模型仍需更多数据或结合 KPL。**

```bash
python scripts/train_bc_player.py --epochs 300
```

### 6.6 下一步

- 扩展样本量：按巅峰榜玩家批量拉取（每玩家 1 页、最多 N 局；低频 + checkpoint），建议先 20–50 名玩家。

```bash
# 慢速批量：每 6s 一次请求，最多 20 次新玩家尝试
python scripts/scrape_camp_batch.py   --max-players 30 --max-attempts 20   --max-games-per-player 2 --max-detail-attempts 3   --sleep 6

# checkpoint: data/external/camp_player/_batch_state.json
# 重建数据集
python scripts/build_player_bp_dataset.py
```

- `--max-detail-attempts` 允许在遇到残缺 Ban 列表时多看几局，而不是只取前 2 局。
- 玩家隐藏详情返回 `-10103` 时立即停止该玩家；隐藏战绩返回空列表。

### 6.7 对局时间与增量重爬

`bp.csv` / `player_bp_peak.parquet` 现在保留：

| 字段 | 来源 | 说明 |
|---|---|---|
| `battle_time` | 列表项 `dtEventTime` | UTC ISO 时间，用于按月/赛季分类 |
| `battle_ts` | 列表项 `dtEventTime` | Unix 秒，排序/增量游标 |
| `battle_time_text` | 列表项 `gametime` | 营地展示时间（如 `11-04 22:25`） |

旧数据在 `build_player_bp_dataset.py` 重建时会从 `battle_list_*.json` 回填时间；当前 306 局已覆盖 `2026-10-21` 至 `2026-11-05`。

增量规则：

- 去重键：`source_user_id + gameSeq + gameSvr + relaySvr + global_order`；
- 重爬同一玩家时只追加新对局，不覆盖旧行；
- `--refresh-existing` 允许重爬已有玩家；
- `--min-refresh-hours` 控制轮换频率，避免每次都从榜单第 1 名开始重复。

一键增量：

```bash
python scripts/update_player_bp.py --max-players 20 --sleep 8 --min-refresh-hours 144
```

它会调用 `scrape_camp_batch.py --refresh-existing`，再重建数据集并输出对局数/时间范围。

> 登录态过期会返回 `-30003`；此时脚本停止，不会继续请求。重新运行 `camp_qr_login.py` 扫码即可。

### 6.8 多区 × 多分路 × 昨日快照

榜单抓取支持 4 个区 × 7 个分路的昨日快照：

```bash
python scripts/scrape_camp_peak.py   --area-types 1 2 3 4 --branch-types 1 2 3 4 5 6 7   --rank-date-types 1 --sleep 0.5
```

- `rankDateType=1` 使用 `lastDayScore/lastDayRank`，文件名带 `_{dateType}`；
- 28 个组合，每组合 500 人；本轮得到 13,531 条、11,577 个唯一玩家；
- `scrape_camp_batch.py` 默认读取 `data/external/camp_peak/peak_*.csv`，按 `(userId, roleId)` 去重，并按 `area × branch` **轮转**（`--rotation segment`），避免一个分段耗尽。
- 每周增量脚本 `update_player_bp.py` 会先刷新这 28 个昨日快照，再跑玩家 BP 增量。

### 6.9 产出率与请求估算

当前状态（531 次有效尝试）：

| 状态 | 数量 | 占比 |
|---|---:|---:|
| `ok`（完整 BP） | 183 | **34.46%** |
| `hidden`（invisible=true） | 248 | 46.70% |
| `empty`（无 invisible 标记） | 39 | 7.34% |
| `no_complete_bp` | 61 | 11.49% |

- 348 player-games / 183 个有效玩家 = **1.902 局/有效玩家**；
- 凑 1,000 player-games 约需 **1,526 次尝试**；
- 每次尝试约 2.0–2.5 个请求（隐藏号只需列表；有效玩家需 1 列表 + 2 详情）→ **2,600–3,400 个请求**（含 28 个榜单快照）；
- 8s/请求约 **5.8–7.6h**，6s 约 **4.3–5.7h**，3s 约 **2.2–2.8h**；
- 若按“1,000 个唯一对局”算（当前 317/531=0.597），约需 1,700 次尝试、3,000–3,800 请求，8s 约 6.7–8.4h。

### 6.10 隐藏率与分段

- 隐藏率 46.70%，空号率 7.34%；两者合计 54.04%；
- 隐藏率 vs `rankScore`：point-biserial **0.037**，Spearman **0.054**，无显著相关；
- 2200–2299：37.0%、2300–2399：47.8%、2400–2499：47.6%（n=21，样本很小）；
- 按 area / branch 的卡方检验 p=0.61 / 0.18，没有显著差异（但新分段每段仅约 1 人，只能作描述）。

### 6.11 缺失对英雄分布的影响

`build_player_bp_dataset.py` 现在输出 `reports/player_bp_sensitivity.json`：

- 观测 190 个玩家，目标榜单 11,506 个唯一玩家；
- 已覆盖 23 / 29 个 area×branch 分段；
- 按 area/branch/score band 做后分层加权：
  - 英雄 Pick 份额平均绝对变化 **0.26 个百分点**；
  - 最大变化 **1.45 个百分点**；
- 最坏情况（缺失玩家英雄分布取 0 或 1）：单个英雄份额的不确定带宽可达 **54.1 个百分点**；
- 关键限制：还有 6 个分段完全没观测到，分层权重无法修正这些分段的构成偏差。

因此：**隐藏/空号缺失对“已覆盖分段”的头部英雄分布影响不大；但对全分段分布仍有结构性风险，必须继续扩 segment 覆盖。**

- 用 `player_bp_peak` 做单局 BC 先验 / 结果模型校准；注意它是**单局排位**，不是 BO7 全局 BP。
- 若需要精确 2000–2500 分段，当前接口已能按 `rankScore` 过滤；无需额外参数。
- token 使用完建议删除 `.secrets/camp_auth.json`；不要把玩家原始 ID/昵称发布到公开仓库。
