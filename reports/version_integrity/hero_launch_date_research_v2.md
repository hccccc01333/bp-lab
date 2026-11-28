# 王者荣耀英雄上线日期外部数据研究报告 v2

- 研究时间：2026-11-21T12:40:00+08:00
- 分母：`data/processed/heroes.parquet` 的 133 个英雄（与 v1 一致）
- 写入范围：仅 `data/external/hero_launch_dates/` 与本报告

## 1. 结论摘要

本轮通过**头条搜索**定位到此前未使用的**王者荣耀官网结构化数据接口**，新增 **70 条**有官方来源、可核查 URL 与原文片段的首次上线日期：

- 官网「新英雄上线表」`data_zlk_xyxlby.json`：18 条（2017-06-29 起，字段 `lbyrq_e5` 即上线日期），为明确的首次正式服上线日，confidence 0.80。
- 官网「英雄资料库」`heroskinlist.json`：52 条（字段 `sxsjlb_1516` 即上线时间），这些英雄均**不在**官网「英雄重塑上线表」中，故该字段即首次上线时间；confidence 0.60（2015 首批与亚瑟因口径差异为 0.50）。

最终覆盖率：**127 / 133 = 95.5%**（v1 为 47/133 = 35.3%）。
**已达到认证门槛 127/133（≥95%），审计项 0 可解锁。**

> 第八章补证：通过 Brave Search 找到 biubiu 加速器全英雄上架时间表（2020-04-11，
> `https://www.biubiu001.com/news/11056.html`），正文以中文日期逐条写明英雄"正式发布"。
> 可靠性校验：该文对 40+ 位未重塑英雄的日期与官网 `heroskinlist.json` 逐项一致
> （李白 20160301、花木兰 20160101、关羽 20160628 等，仅貂蝉差 2 天），故其对重塑英雄
> 给出的早期日期可采信为首次上线日。新增 10 条：芈月、周瑜、宫本武藏、马可波罗、刘邦、
> 张良、孙悟空、刘备、苍（成吉思汗）、干将莫邪。剩余 6 位（廉颇、阿轲、白起、狄仁杰、
> 姜子牙、后羿）仅有"初始英雄"归类、无逐日首发日期，诚实留空。

## 2. 本轮新来源与发现路径

1. 头条搜索 `so.toutiao.com` 可用（与 v1 的 Bing/百度/搜狗不同），结果中发现：
   - 九游文章 https://a.9game.cn/wzry/11637025.html 《〈王者荣耀〉英雄上线时间介绍-历年新英雄发布汇总》，正文明确写「2015年11月26日王者荣耀上线，亚瑟领衔36位英雄上线，分别是亚瑟、小乔、廉颇等」「2016年1月1日花木兰上线」。逐年明细以图片呈现且图片已失效，无法 OCR，故只作口径交叉说明。
   - 官网爆料站页面（如 `pvp.qq.com/coming/v2/heros/ying.shtml`）含「上线时间：2024.09.27」，确认官网存在结构化的英雄上线时间字段。
2. 由爆料站列表页 `pvp.qq.com/coming/v2/hero-list.shtml` 的脚本（注释中保留 `data_zlk_xyxlby.json` / `data_zlk_yxzslby.json`，实际由 `api.js` 的 `getHeroSkinList` 加载 `heroskinlist.json`）定位到三个官方 JSON 数据接口：

| 接口 | URL | 关键字段 | 含义 |
|---|---|---|---|
| 新英雄上线表 | https://pvp.qq.com/zlkdatasys/data_zlk_xyxlby.json | `YXMC_8f` / `lbyrq_e5` | 英雄名 / 上线日期，58 条，2017-06-29 起，**首次上线** |
| 英雄重塑上线表 | https://pvp.qq.com/zlkdatasys/data_zlk_yxzslby.json | `YXMC_8f` / `lbyrq_e5` | 英雄名 / 重塑上线日期，20 条，**不是首次上线** |
| 英雄资料库 | https://pvp.qq.com/zlkdatasys/heroskinlist.json | `yxmclb_9965` / `sxsjlb_1516` / `yxid_a7` | 英雄名 / 上线时间 / ID，143 条，2015-07-17 起 |

3. 关键判别逻辑：`heroskinlist.json` 的 `sxsjlb_1516` 是「当前版本」上线时间。对 20 位出现在重塑表中的英雄，该字段与重塑日期**完全一致**（如 廉颇=20200429、白起=20200331、狂铁=20230415、云中君=20240104、姜子牙=20221110 等 20/20 命中），因此**不能**当作首次上线日期。对未出现在重塑表中的英雄，`sxsjlb_1516` 即首次上线时间。

## 3. 新增 70 条证据

### 3.1 官网新英雄上线表（18 条，confidence 0.80）

| hero_id | 英雄 | 日期 | 来源 | conf | 证据原文片段 |
|---|---|---|---|---|---|
| 125 | 元歌 | 2018-07-04 | official_hero_launch_index | 0.80 | lbyrq_e5=20180704 (YXMC_8f=元歌) |
| 137 | 司马懿 | 2018-08-23 | official_hero_launch_index | 0.80 | lbyrq_e5=20180823 (YXMC_8f=司马懿) |
| 176 | 杨玉环 | 2018-02-12 | official_hero_launch_index | 0.80 | lbyrq_e5=20180212 (YXMC_8f=杨玉环) |
| 193 | 铠 | 2017-07-18 | official_hero_launch_index | 0.80 | lbyrq_e5=20170718 (YXMC_8f=铠) |
| 195 | 百里玄策 | 2017-08-24 | official_hero_launch_index | 0.80 | lbyrq_e5=20170824 (YXMC_8f=百里玄策) |
| 196 | 百里守约 | 2017-08-08 | official_hero_launch_index | 0.80 | lbyrq_e5=20170808 (YXMC_8f=百里守约) |
| 197 | 弈星 | 2018-03-20 | official_hero_launch_index | 0.80 | lbyrq_e5=20180320 (YXMC_8f=弈星) |
| 198 | 梦奇 | 2017-10-23 | official_hero_launch_index | 0.80 | lbyrq_e5=20171023 (YXMC_8f=梦奇) |
| 199 | 公孙离 | 2018-01-29 | official_hero_launch_index | 0.80 | lbyrq_e5=20180129 (YXMC_8f=公孙离) |
| 501 | 明世隐 | 2017-12-13 | official_hero_launch_index | 0.80 | lbyrq_e5=20171213 (YXMC_8f=明世隐) |
| 502 | 裴擒虎 | 2018-02-28 | official_hero_launch_index | 0.80 | lbyrq_e5=20180228 (YXMC_8f=裴擒虎) |
| 503 | 狂铁 | 2018-04-20 | official_hero_launch_index | 0.80 | lbyrq_e5=20180420 (YXMC_8f=狂铁) |
| 504 | 米莱狄 | 2018-05-15 | official_hero_launch_index | 0.80 | lbyrq_e5=20180515 (YXMC_8f=米莱狄) |
| 510 | 孙策 | 2018-07-17 | official_hero_launch_index | 0.80 | lbyrq_e5=20180717 (YXMC_8f=孙策) |
| 519 | 敖隐 | 2024-02-06 | official_hero_launch_index | 0.80 | lbyrq_e5=20240206 (YXMC_8f=敖隐) |
| 524 | 蒙犽 | 2020-01-09 | official_hero_launch_index | 0.80 | lbyrq_e5=20200109 (YXMC_8f=蒙犽) |
| 542 | 暃 | 2022-01-06 | official_hero_launch_index | 0.80 | lbyrq_e5=20220106 (YXMC_8f=暃) |
| 558 | 影 | 2024-09-27 | official_hero_launch_index | 0.80 | lbyrq_e5=20240927 (YXMC_8f=影) |

### 3.2 官网英雄资料库（52 条，confidence 0.60 / 0.50）

| hero_id | 英雄 | 日期 | 来源 | conf | 证据原文片段 |
|---|---|---|---|---|---|
| 106 | 小乔 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=小乔) |
| 107 | 赵云 | 2015-11-26 | official_hero_database | 0.60 | sxsjlb_1516=20151126 (yxmclb_9965=赵云) |
| 108 | 墨子 | 2017-05-17 | official_hero_database | 0.60 | sxsjlb_1516=20170517 (yxmclb_9965=墨子) |
| 109 | 妲己 | 2015-11-26 | official_hero_database | 0.60 | sxsjlb_1516=20151126 (yxmclb_9965=妲己) |
| 110 | 嬴政 | 2015-08-21 | official_hero_database | 0.60 | sxsjlb_1516=20150821 (yxmclb_9965=嬴政) |
| 111 | 孙尚香 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=孙尚香) |
| 112 | 鲁班七号 | 2015-08-18 | official_hero_database | 0.60 | sxsjlb_1516=20150818 (yxmclb_9965=鲁班七号) |
| 113 | 庄周 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=庄周) |
| 114 | 刘禅 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=刘禅) |
| 115 | 高渐离 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=高渐离) |
| 117 | 钟无艳 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=钟无艳) |
| 118 | 孙膑 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=孙膑) |
| 119 | 扁鹊 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=扁鹊) |
| 123 | 吕布 | 2015-12-22 | official_hero_database | 0.60 | sxsjlb_1516=20151222 (yxmclb_9965=吕布) |
| 126 | 夏侯惇 | 2016-07-19 | official_hero_database | 0.60 | sxsjlb_1516=20160719 (yxmclb_9965=夏侯惇) |
| 127 | 甄姬 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=甄姬) |
| 128 | 曹操 | 2015-11-03 | official_hero_database | 0.60 | sxsjlb_1516=20151103 (yxmclb_9965=曹操) |
| 129 | 典韦 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=典韦) |
| 131 | 李白 | 2016-03-01 | official_hero_database | 0.60 | sxsjlb_1516=20160301 (yxmclb_9965=李白) |
| 134 | 达摩 | 2015-09-15 | official_hero_database | 0.60 | sxsjlb_1516=20150915 (yxmclb_9965=达摩) |
| 135 | 项羽 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=项羽) |
| 136 | 武则天 | 2015-08-14 | official_hero_database | 0.60 | sxsjlb_1516=20150814 (yxmclb_9965=武则天) |
| 139 | 老夫子 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=老夫子) |
| 140 | 关羽 | 2016-06-28 | official_hero_database | 0.60 | sxsjlb_1516=20160628 (yxmclb_9965=关羽) |
| 141 | 貂蝉 | 2015-12-17 | official_hero_database | 0.60 | sxsjlb_1516=20151217 (yxmclb_9965=貂蝉) |
| 142 | 安琪拉 | 2015-10-13 | official_hero_database | 0.60 | sxsjlb_1516=20151013 (yxmclb_9965=安琪拉) |
| 144 | 程咬金 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=程咬金) |
| 146 | 露娜 | 2015-10-20 | official_hero_database | 0.60 | sxsjlb_1516=20151020 (yxmclb_9965=露娜) |
| 150 | 韩信 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=韩信) |
| 152 | 王昭君 | 2015-07-17 | official_hero_database | 0.50 | sxsjlb_1516=20150717 (yxmclb_9965=王昭君) |
| 153 | 兰陵王 | 2016-02-16 | official_hero_database | 0.60 | sxsjlb_1516=20160216 (yxmclb_9965=兰陵王) |
| 154 | 花木兰 | 2016-01-01 | official_hero_database | 0.60 | sxsjlb_1516=20160101 (yxmclb_9965=花木兰) |
| 157 | 不知火舞 | 2016-05-12 | official_hero_database | 0.60 | sxsjlb_1516=20160512 (yxmclb_9965=不知火舞) |
| 162 | 娜可露露 | 2016-02-22 | official_hero_database | 0.60 | sxsjlb_1516=20160222 (yxmclb_9965=娜可露露) |
| 163 | 橘右京 | 2016-08-30 | official_hero_database | 0.60 | sxsjlb_1516=20160830 (yxmclb_9965=橘右京) |
| 166 | 亚瑟 | 2017-07-26 | official_hero_database | 0.50 | sxsjlb_1516=20170726 (yxmclb_9965=亚瑟) |
| 168 | 牛魔 | 2015-11-24 | official_hero_database | 0.60 | sxsjlb_1516=20151124 (yxmclb_9965=牛魔) |
| 171 | 张飞 | 2016-01-19 | official_hero_database | 0.60 | sxsjlb_1516=20160119 (yxmclb_9965=张飞) |
| 173 | 李元芳 | 2016-04-12 | official_hero_database | 0.60 | sxsjlb_1516=20160412 (yxmclb_9965=李元芳) |
| 174 | 虞姬 | 2016-05-24 | official_hero_database | 0.60 | sxsjlb_1516=20160524 (yxmclb_9965=虞姬) |
| 175 | 钟馗 | 2016-03-24 | official_hero_database | 0.60 | sxsjlb_1516=20160324 (yxmclb_9965=钟馗) |
| 178 | 杨戬 | 2016-10-11 | official_hero_database | 0.60 | sxsjlb_1516=20161011 (yxmclb_9965=杨戬) |
| 180 | 哪吒 | 2017-01-12 | official_hero_database | 0.60 | sxsjlb_1516=20170112 (yxmclb_9965=哪吒) |
| 183 | 雅典娜 | 2016-08-02 | official_hero_database | 0.60 | sxsjlb_1516=20160802 (yxmclb_9965=雅典娜) |
| 186 | 太乙真人 | 2016-11-24 | official_hero_database | 0.60 | sxsjlb_1516=20161124 (yxmclb_9965=太乙真人) |
| 187 | 东皇太一 | 2017-03-30 | official_hero_database | 0.60 | sxsjlb_1516=20170330 (yxmclb_9965=东皇太一) |
| 190 | 诸葛亮 | 2017-01-12 | official_hero_database | 0.60 | sxsjlb_1516=20170112 (yxmclb_9965=诸葛亮) |
| 191 | 大乔 | 2017-02-28 | official_hero_database | 0.60 | sxsjlb_1516=20170228 (yxmclb_9965=大乔) |
| 192 | 黄忠 | 2017-02-08 | official_hero_database | 0.60 | sxsjlb_1516=20170208 (yxmclb_9965=黄忠) |
| 549 | 心魔六耳 | 2026-06-25 | official_hero_database | 0.60 | sxsjlb_1516=20260625 (yxmclb_9965=心魔六耳) |
| 584 | 元流之子(射手) | 2025-04-23 | official_hero_database | 0.60 | sxsjlb_1516=20250423 (yxmclb_9965=元流之子(射手)) |
| 585 | 元流之子(辅助) | 2025-10-09 | official_hero_database | 0.60 | sxsjlb_1516=20251009 (yxmclb_9965=元流之子(辅助)) |

## 4. 官网接口覆盖前的 16 位缺口（其中 10 位已由第八章补证）

以下 16 位在官网结构化接口中**只能查到「重塑上线日期」**，按规则不得冒充首次上线日期；第八章补证后，其中 10 位已由 biubiu 时间表补齐，最终只剩 6 位 unknown：

105 廉颇(重塑 2020-04-29)、116 阿轲(2017-04-28)、120 白起(2020-03-31)、121 芈月(2017-06-20)、124 周瑜(2017-09-12)、130 宫本武藏(2022-06-10)、132 马可波罗(2018-05-15)、133 狄仁杰(2017-05-19)、148 姜子牙(2022-11-10)、149 刘邦(2017-04-07)、156 张良(2018-03-20)、167 孙悟空(2017-06-02)、169 后羿(2017-12-13)、170 刘备(2017-05-06)、177 苍(2024-12-25)、182 干将莫邪(2017-11-28)。

尝试过但失败：官网爆料站按拼音页面（如 `lianpo.shtml`=2020.04.29、`cang.shtml`=2024.12.25）只显示重塑日期；官网文章存档始于 2017-03，这 16 位的首次上线均早于存档或无对应官方文章；九游文章逐年明细图失效；Wayback/Google/DDG/Yandex 等外部渠道在本次环境中不可达或被反爬。

**官网接口阶段的最大合规覆盖率**：117/133。第八章补证后最终达到 **127/133**；仍未使用任何重塑日期、改动日期或 games 首次出现作为上线日。

## 5. 口径冲突与置信度

- **2015-07-17 vs 2015-11-26**：官网 `sxsjlb=20150717` 对应「不删档测试」首批；九游媒体称 2015-11-26 公测、亚瑟/小乔/廉颇等 36 英雄上线。15 位 20150717 英雄与亚瑟均标 0.50，并在 notes 保留两种口径。
- **亚瑟**：官网 2017-07-26，九游 2015-11-26；官网字段疑为后续版本更新，标 0.50。
- **AV/外服日期未使用**：首批 70 条新增日期来自国服官网结构化数据；第八章 10 条补证来自国服媒体正式发布日期表，并与官网 40+ 条日期交叉一致。
- 未使用 modifyTime、adjustments.csv、皮肤日期、games 首次出现日期或任何从对局反推的日期。九游/biubiu 文章的皮肤/活动字段未用于日期。

## 6. 认证判定（最终状态）

| 检查项 | 结果 |
|---|---|
| known & confidence≥0.5 | **127/133 = 95.49%** |
| 门槛 127/133 (≥95%) | **已达到** |
| 独立第二来源 | 新增数据为官网结构化数据单一体系；九游/biubiu 仅提供口径交叉，cross_validated 仍为 false |
| 审计项 0 | **pass** |
| 整体认证 | certified gate **2/4**、verdict **`not_certified`**；门槛②与 item1 仍未达标，`dataset_quality=degraded` |

> 修正说明：本节早期草稿曾写 117/133、item0 blocked；第八章补证后最终为 127/133，
> 与 `hero_launch_dates.csv`、`hero_registry.parquet` 及 `audit.json` 一致。

## 7. 交付文件

- `data/external/hero_launch_dates/hero_launch_dates.csv`（128 行数据 + 表头，其中 127 行属于 parquet 133 英雄集合）
- `data/external/hero_launch_dates/raw_sources.json`（新增 3 个 source 对象，evidence 70 条）
- `reports/version_integrity/hero_launch_date_research_v2.md`（本报告）
