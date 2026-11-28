# 官网英雄关系 / 能力条

## 1. 数据源

`https://pvp.qq.com/web201605/herodetail/<id>.shtml`（也可用拼音 slug，如 `wangwei.shtml`）是**静态 GBK 页面**，
不需要登录、没有接口签名，是公开渠道里唯一同时给出下面两组数据的来源：

| 区块 | 内容 | 页面结构 |
|---|---|---|
| 英雄关系 | 最佳搭档 / 压制英雄 / 被压制英雄，每类 2 条，每条附一句官方理由 | 三个 tab，`.hero-info` × 3 |
| 能力条 | 生存能力 / 攻击伤害 / 技能效果 / 上手难度 | `.cover-list` 四个 `i.ibar` 的 `width:%` |
| 其它 | 称号、官方定位、技能名/冷却/消耗/描述、上线日期 | `.cover-*`、`.skill-*` |

英雄 id 表来自 `js/herolist.json`（`ename` / `cname` / `id_name` / `title` / `hero_type` / `time`），
当前 134 个英雄。

**与营地 App 的关系数据不是一回事**：官网写的是策划设定的克制理由（设计意图），
营地 `data/processed/camp_hero_relations_ui.jsonl` 是实测的克制/搭配指数（样本统计）。
两套数据互补，不要合并成同一列，也不要用官网关系替换营地指数。

## 2. 抓取

```bash
# 单个英雄
python scripts/scrape_official_hero_relations.py --hero-ids 138

# 全量（134 个，0.4s 间隔，可断点续抓）
python scripts/scrape_official_hero_relations.py --resume --sleep 0.4

# 只改了解析规则：用本地 raw 页重跑，不发请求
python scripts/scrape_official_hero_relations.py --reparse
```

原始页面落在 `data/external/official_hero/<id>.shtml`（已 gitignore），解析结果落在
`data/processed/official_hero_relations.jsonl`，再由它生成两个 KB 表。

## 3. 产物

`data/kb/hero_relations_official.csv`（134 英雄 × 6 条 = 804 行，单行一条边）

| 列 | 说明 |
|---|---|
| `hero_id` / `hero_name` | 本地 hero_id（与 `heroes.parquet` 同一套） |
| `relation` | `partner` / `counters` / `countered_by` |
| `rank` | 页面展示顺序，1 起 |
| `other_id` / `other_name` / `other_role` | 对位英雄；`other_role` 取自 `data/kb/hero_roles_133.csv` |
| `note` | 官方理由原文（已去掉 `英雄名：` 前缀） |

`data/kb/hero_abilities_official.csv`（134 行）

| 列 | 说明 |
|---|---|
| `title` / `official_role` / `release_date` | 称号 / 法师·战士·坦克·刺客·射手·辅助 / 上线日期（老英雄可能为空） |
| `生存能力` `攻击伤害` `技能效果` `上手难度` | **0–100 的百分比**（页面 bar 宽度），不是 1–5 星 |
| `skill_names` | `\|` 分隔，顺序同页面（被动在前） |

> 注意：`herolist.json` 里的 `roles` 字段语义不明（赵云=2、妲己=3、王维=2），
> 不能当分路用；分路一律用 `data/kb/hero_roles_133.csv` 的 `default_role`。

## 4. 页面有两种布局（维护提示）

- 旧布局：`<div class="hero-info l info">` + `.hero-f1` 标签 + `.hero-list-desc`，头像 `data-src`。
- 新布局（赵云/貂蝉/亚连/澜）：`<div class="hero-info">` + `.hero-relate-cards`，标签只在 tab 里，
  部分页面的 `<img>` 只有 `heroimg/113/` 而没有 `data-src`。

解析器按 `data-src` → `href="<id>.shtml"` → `heroimg/<id>/` 三种方式取 id 并去重，标签缺失时回退到 tab 顺序。
新增英雄后如果 `--reparse` 报 `empty_relations`，先看页面是不是第三种布局。

## 5. 示例：王维（138，2026-09-23 上线）

| 维度 | 值 |
|---|---|
| 称号 / 定位 | 空山遗客 / 法师 |
| 能力条 | 生存 60 · 攻击 60 · 技能 90 · 上手 70 |
| 技能 | 雾我无相（被动）/ 空山入障 / 江流渺渺 / 天地一念 |
| 最佳搭档 | 鬼谷子（前期清线、拉人接山水碰撞）、鲁班大师（带位移支援、链子接退场） |
| 压制 | 嬴政（多段伤害被被动闪避）、鲁班七号（无位移呆射被一二技能卷入） |
| 被压制 | 心魔六耳（高爆发快速消耗被动层数）、妲己（连招爆发 + 2 技能控制） |

营地实测口径下王维的克制名单完全不同（克制 阿古朵/李白/狄仁杰，被 镜/元流之子/高渐离 克制，
双排 赵怀真/哪吒/孙权/大禹/苍），这也说明两套数据分别回答“策划想让谁克制谁”和“谁真的赢得多”。

## 6. 覆盖缺口

官网 134 个英雄 = 本地 KB 133 个 + **刀锋宝贝（646，2026-11-17 上线）**。
本地 `heroes.parquet` / `hero_roles_133.csv` 还没有这个英雄，补数前它不会出现在训练特征里。
