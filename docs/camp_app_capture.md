# 营地 App 英雄关系数据：本地授权抓取说明

目标接口：

```text
POST https://ssl.kohsocialapp.qq.com:10001/hero/getheroextrainfo
```

它不是 H5 公开接口，需要 **App 原生登录态**（`msdkToken` / `sig` / `timestamp` / `msdkEncodeParam` 等）。H5 扫码 token 调它会返回 `-30003`，公开 H5 页面在未登录 App 时只显示“数据统计中”。

本项目只支持账号本人在自己设备上、对自己账号可见的数据做低频读取；不支持共享 token、伪装客户端或绕过签名。

---

## 1. 抓一次请求

在本人手机上用 Charles / mitmproxy 打开营地 App 的英雄详情页，抓一条：

```text
POST /hero/getheroextrainfo
```

保存为本地文件（路径因环境而异，仓库中仅 `.secrets/` 目录被忽略）：

```text
<REPO_ROOT>/.secrets/camp_app_headers.json
```

支持两种格式：

```json
{
  "url": "https://ssl.kohsocialapp.qq.com:10001/hero/getheroextrainfo?heroid=503&...",
  "headers": {
    "token": "<APP_TOKEN>",
    "msdkToken": "<MSDK_TOKEN>",
    "sig": "<SIG>",
    "timestamp": "<TIMESTAMP>",
    "msdkEncodeParam": "<PARAM>",
    "gameOpenId": "<...>",
    "openId": "<...>",
    "userId": "<...>",
    "roleId": "<...>",
    "areaId": "3",
    "serverId": "3306",
    "user-agent": "...",
    "x-requested-with": "com.tencent.gamehelper.smoba"
  }
}
```

或：

```json
{
  "params": { "heroid": "503", "token": "...", "msdkToken": "..." },
  "headers": { "user-agent": "...", "x-requested-with": "..." }
}
```

`.secrets/` 已被 gitignore；不要把该文件发到聊天或提交仓库。

---

## 2. 先测一个英雄

```bash
python scripts/scrape_camp_hero_extra.py \
  --headers-file .secrets/camp_app_headers.json \
  --limit 1 --sleep 0
```

成功时会看到：

```text
[hero-extra] using captured App headers ...
[hero-extra] 1/1 ok=1
```

失败：

- `-30003`：App 登录态过期或字段不完整，重新抓一次；
- `-30314`：请求头缺少登录字段；
- 其他错误：检查 URL / 请求方法 / Host。

---

## 3. 拉全量并构建关系表

```bash
python scripts/scrape_camp_hero_extra.py \
  --headers-file .secrets/camp_app_headers.json \
  --sleep 2

python scripts/build_camp_hero_relations.py \
  --raw data/external/camp_hero_extra
```

产物：

```text
data/external/camp_hero_extra/<hero_id>.json
data/processed/camp_hero_relations.parquet
reports/camp_hero_relations.json
```

字段：

| 字段 | 含义 |
|---|---|
| `kind=counter` | 该英雄克制谁，`weight=kzParam` |
| `kind=countered` | 该英雄被谁克制，`weight=bkzParam` |
| `kind=duo` | 双人组合，`show_rate` / `win_rate` |
| `kind=trio` | 三人组合，`show_rate` / `win_rate` |

---

## 4. 模拟器 UI 路径（2026-11 实测，推荐）

不抓包、不读 token，直接用官方 App 的 WebView 页面 + ADB UI dump。适合“H5 token 拿不到、
但本人账号已经在 App 登录”的场景。

### 4.1 环境

- 安卓模拟器（安装路径因环境而异），Android 15，ADB `127.0.0.1:16384`；
- 官方营地 **arm64 版** `10.114.1028`（应用宝 `com.tencent.gamehelper.smoba`；官网旧
  `TTWZ_android_...apk` 只有 `armeabi-v7a`，模拟器 x86_64 装不上）；
- 本人账号在模拟器里完成登录/手机号绑定。

### 4.2 采集

```bash
python scripts/scrape_camp_hero_relations_ui.py \
  --adb "<MUMU_INSTALL_DIR>/nx_main/adb.exe" \
  --serial 127.0.0.1:16384 \
  --sleep 0.2 --initial-wait 3 --load-timeout 10 \
  --out data/processed/camp_hero_relations_ui.jsonl \
  --report reports/camp_hero_relations_ui.json
```

脚本对每个英雄：

1. 打开 `smobagamehelper://web?url=...hero-detail.html?heroid=<id>`；
2. `uiautomator dump` 当前 WebView；
3. 解析 `克制 / 被克制 / 双排组合 / 三排组合` 四个 tab 的全部文本（包括屏幕外节点）。

133 个英雄约 10–15 分钟。

### 4.3 已知坑

- Android 15 的 `uiautomator dump` 经常返回 137/139，但仍可能写出文件；脚本会检查
  XML 大小并重试。
- 如果上一次采集的 Python/adb 进程没退干净，会在设备上留下多个 `uiautomator`，
  导致 `UiAutomationService already registered`。采集前确认只有一个进程：
  `Get-CimInstance Win32_Process | ? { $_.CommandLine -match 'scrape_camp_hero_relations_ui.py' }`。
- App 连续开 100+ 个 WebView 页面后会卡在 splash；脚本默认不自动重启，遇到失败时
  先 `am force-stop` 再启动到 `MainActivity`。
- 双排三列是 **列序**：出场率增益、胜率增益、搭配指数；不是逐行三项。
- `元流之子...` 用页面 role 解析；没有 role 的“元流之子”保留为不可映射。

结果与模型增益见 [agent_v14_relations.md](agent_v14_relations.md)。

### 4.4 全量英雄热度榜

App「游戏 → 英雄 → 英雄热度榜 → 全部」是 Flutter，`uiautomator` 无文本，需要截图 + OCR：

```bash
python scripts/scrape_camp_hero_rank_app.py \
  --segments all,peak,top,match \
  --data-date 2026-11-07 \
  --max-scrolls 40
```

注意：

- 列表是懒加载，必须慢慢滚（脚本用 550px / 900ms）；全屏快滑会跳行；
- 每个段位 124–133 个英雄；`赛事`段位只有 82 个有出场记录的英雄；
- 最后一行可能被屏幕裁掉，脚本用后缀匹配（如“娥”→“嫦娥”）；
- `赛事`段位与 KPL 同期 Pick/Ban 相关 0.98，是 nowcast/泄漏，不能做赛前先验；
- 需要逐日跑并保留 `data_date`，不能用当前快照回填历史。

---

## 5. 边界

- 只用于本人账号可见的公开/非隐藏数据；
- 低频请求（默认 2 秒/英雄，124 个约 4 分钟），不并发；
- 不保存/打印 token；
- 不用该数据做账号共享、代练、伪装或绕过风控；
- 关系数据是否提升模型必须经过 10 月/11 月独立验证，不能直接替换 v9。
