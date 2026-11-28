# 天元之弈数据站抓取说明

数据源：<https://tianyuanzhiyi.com>。英雄页（例如 <https://tianyuanzhiyi.com/hero/646>）
是 Next.js 前端，页面上的每个板块都通过公开 JSON API 加载。本项目的抓取器直接调用这些 API，
不需要浏览器渲染，也不需要登录。

## 1. 可以抓到的数据

| 页面板块 | API | 原始文件 |
| --- | --- | --- |
| 综合表现（分路出场/胜率、召唤师技能） | `/api/herostats/combined` | `heroes/<id>/combined.json` |
| 阵营表现、总胜率、选用顺序胜率、禁用顺序/禁用率 | `/api/hero/bp` | `heroes/<id>/bp.json` |
| 克制 / 被克制 / 好搭档 / 坏搭档 / 对位（全英雄） | `/api/hero/analysis?full=1` | `heroes/<id>/analysis_full.json` |
| 英雄调整历史（含技能改动明细） | `/api/hero/adjustments` | `heroes/<id>/adjustments.json` |
| 高光时刻 | `/api/hero/highlights` | `heroes/<id>/highlights.json` |
| 局内行为数据 | `/api/hero/behavior` | `heroes/<id>/behavior.json` |
| 胜负时长分布 | `/api/detail/specifyheroperiod` | `heroes/<id>/period.json` |
| 出装（分槽位/六神装/胜率榜/异动） | `/api/hero/equip` | `heroes/<id>/equip.json` |
| 皮肤分布 | `/api/herostats/skin` | `heroes/<id>/skin.json` |
| 打野路线 | `/api/jungle-route` | `heroes/<id>/jungle_route.json` |
| 出场率/胜率/BP率趋势（全分段/1350+/顶端排位/巅峰千强/百强/万强） | `/api/herostats/trends` | `heroes/<id>/trends_m<mode>.json` |
| 技能/分路/皮肤/装备趋势 | `/api/herostats/*/trends`、`/api/equipment/hero/trends` | `heroes/<id>/trends_*.json` |
| 战力梯度、战力趋势、排名趋势、玩家榜、最低上榜分 | `/api/hero/power*` | `heroes/<id>/power*.json`（`--deep`） |
| 分路技能、分路出装、分路皮肤 | 带 `position` 参数的出装/技能接口 | `heroes/<id>/*_p<pos>.json`（`--position-variants` 或 `--deep`） |
| 英雄列表、热门英雄、版本表 | `/api/allheroes` 等 | `heroes.json`、`global/*.json` |
| 全局装备/技能统计、趋势、英雄使用分布、异动 | `/api/equipment/*`、`/api/skill/*` | `global/*.json` |

模式 ID：`1`=全分段、`3`=1350+、`4`=顶端排位、`5`=巅峰千强、`8`=巅峰百强、`9`=巅峰万强。

## 2. 运行方式

```powershell
$env:PYTHONPATH = "src"

# 核心数据（所有英雄，约 2800 个请求）
python -m kplbp.data.tianyuan_scraper --qps 4 --max-workers 4

# 只抓指定英雄做测试
python -m kplbp.data.tianyuan_scraper --heroes 646 107

# 只追加分路变体（每英雄 18 个请求：技能/出装/皮肤 × 6 个分路）
python -m kplbp.data.tianyuan_scraper --position-variants --qps 4 --max-workers 4

# 追加战力榜、玩家榜等所有深层数据（包含分路变体，请求量翻倍以上）
python -m kplbp.data.tianyuan_scraper --deep --qps 3 --max-workers 3
```

常用参数：

- `--date YYYY-MM-DD`：指定快照日期（默认取站点返回的最新趋势日期）。
- `--heroes ID|名称 ...`：只抓这些英雄。
- `--refresh`：忽略本地缓存重新下载。
- `--retries N` / `--timeout 秒`：重试次数与单次请求超时。
- `--qps` / `--max-workers`：限速与并发。站点在并发较高时会明显变慢甚至挂起，
  **建议使用默认值或更低**。
- `--no-normalize`：只下载原始 JSON，不生成 CSV。

抓取器特性：断点续抓（已存在的文件直接复用）、指数退避重试、全局限速、错误清单
（`manifest.json`）、完整性目录（`raw_catalog.jsonl`）。

## 3. 输出结构

```
data/raw/tianyuan/<快照日期>/
├── manifest.json              # 快照元信息、请求统计、失败清单
├── heroes.json                # 英雄列表
├── heroes/<英雄ID>/*.json     # 每个英雄每个板块的原始响应
└── global/*.json              # 全局装备/技能等原始响应

data/processed/tianyuan/<快照日期>/
├── heroes.csv                 # 英雄 ID、名称、分路
├── summary.csv                # 每英雄一行：胜率/出场率/BP率/关系数量等
├── position_stats.csv         # 分路出场率与胜率
├── bp_overall.csv             # 阵营胜率、选禁顺序汇总、禁用率
├── bp_slots.csv               # 每一楼层的选取/禁用胜率与频率
├── relations.csv              # 克制/被克制/搭档/对位（含场次与指数）
├── adjustments.csv / adjustment_details.csv
├── trends.csv                 # 各模式每日胜率/出场率/禁用率
├── item_trends.csv            # 技能/分路/皮肤/装备趋势明细
├── power.csv / power_history.csv
├── equipment.csv              # 出装明细
├── skill_by_position.csv / position_equipment.csv / position_skins.csv
├── behavior.csv / periods.csv / highlights.csv / skins.csv / jungle_routes.csv
├── global_*.csv / versions.csv
└── raw_catalog.jsonl          # 所有原始响应的完整目录（保证不漏数据）
```

所有 CSV 使用 UTF-8 BOM 编码，可直接用 Excel 打开。

## 4. 注意事项

- 站点声明 BP 数据为“近 7 日”滚动窗口；历史日期参数只用于筛选，不改变统计口径。
- BP 接口拒绝 2026-01-09 之前的数据查询（HTTP 403）；趋势接口不受此限制。
- 历史深度因英雄而异：老英雄（如赵云）的趋势可回溯到 2025-05-11（558 个日度快照），
  新英雄（如刀锋宝贝）只有 3 个快照点，属正常现象。
- 个别分路变体返回 HTTP 400（该英雄无该分路数据），会记录在 `manifest.json`。
- 数据版权归原站所有；引用请注明出处（站点原始响应中也带有 `serverCached` 版权提示）。
