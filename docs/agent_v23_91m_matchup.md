# v23：91m 巅峰千强同分路对位先验

> 数据源：`91m` 的公开 `getExplorer`（英雄对位）接口。  
> 规模：**5 个分路、135 个英雄、4,366 个有向对位**，全部抓取成功。  
> 用途：当前版本的 **live 对位先验**；接口只给当前快照，不能直接回测历史。

---

## 1. 接口

页面：<https://pvp.91m.top/explorer?gameType=wzry>

```http
POST https://api.91m.top/hero/app?type=getExplorer&gameType=wzry
Content-Type: application/x-www-form-urlencoded

extraData={"blueCamp":[{"id":509,"position":4}],
           "redCamp":[{"id":525,"position":4}]}
```

- `position`：`0` 对抗路、`1` 中路、`2` 发育路、`3` 打野、`4` 游走。
- 每个 camp 只填 1 个英雄、其余留空，表示“该分路是这个英雄，其他位置不限”。
- 返回 `data.base`：

```json
{"allPickTimes":1874,"campWinTimes_1":990,"campWinRate_1":52.82,
 "campWinTimes_2":884,"campWinRate_2":47.17}
```

- `campWinRate_1` 是**蓝方**该英雄的胜率，所以是**分边**的。
- 正反各查一次，合并后得到与边侧无关的对位胜率。

站点定位是“巅峰千强”；接口本身不返回日期，按对局量级和每日 09:00 更新推断，窗口约为最近 7 天。

## 2. 抓取范围

分路英雄池来自 `getRanking&aid=0&cid=1..5`：

| 分路 | cid | 英雄数 | 有向对位 | 有对局 | n≥100 | 中位 n |
|---|---:|---:|---:|---:|---:|---:|
| 对抗路 | 1 | 33 | 1,056 | 926 | 561 | 159 |
| 中路 | 2 | 30 | 870 | 868 | 475 | 124.5 |
| 发育路 | 3 | 23 | 506 | 506 | 394 | 285 |
| 打野 | 4 | 34 | 1,122 | 1,122 | 608 | 118.5 |
| 游走 | 5 | 29 | 812 | 811 | 418 | 104 |

合计 4,366 个唯一有向对位；`n=0` 只有 178 个（4.1%），`n≥100` 3,522 个，`n≥1000` 429 个。  
冷门对位样本很少，入模前必须按 `n` 收缩。

## 3. 矩阵

`scripts/fetch_91m_matchups.py` 产出：

```text
data/processed/91m/matchup_raw/matchups_*.jsonl   # 原始行（构建时去重）
data/processed/91m/matchup_matrix.npz
reports/91m_matchups.json
```

`matchup_matrix.npz`：

| 字段 | 形状 | 含义 |
|---|---|---|
| `hero_ids` | 135 | 英雄 ID |
| `role_names` | 5 | 分路 |
| `win_rate` | 5×135×135 | 蓝方 a 对红方 b 的胜率（分边） |
| `n` | 5×135×135 | 该有向对位的对局数 |
| `combined_win` | 5×135×135 | a 在蓝+红两边的合计胜率（双向合并） |
| `combined_n` | 5×135×135 | 双向合计对局数 |
| `shrunk` | 5×135×135 | 向 50% 做 Beta-Binomial 收缩后的胜率 |

`combined_win[a,b] + combined_win[b,a] = 1`；`shrunk` 使用 `k=100`。

`scripts/build_matchup_prior.py` 再把 135 英雄映射到 `feature_spec_full.json` 的 124 个模型英雄：

```text
data/processed/91m/matchup_prior.npz
  prior                     5×124×124  # combined_win - 0.5（含英雄强度）
  prior_side                5×124×124  # 蓝方视角 win_rate - 0.5
  prior_shrunk              5×124×124  # 按 n/(n+200) 收缩
  prior_residual            5×124×124  # 剔除英雄强度后的对位残差
  prior_residual_shrunk     5×124×124  # 残差再按 n/(n+200) 收缩
  n                         5×124×124
```

### 3.1 为什么要做残差

原始对位胜率大部分是“英雄本身强不强”，不是“克制”。例如盾山 vs 张飞原始 59.1%，
但盾山本身就是高胜率英雄；用 `scripts/build_matchup_residuals.py` 拟合

```text
logit(p_ij) = s_i - s_j + r_ij
```

把英雄强度 `s` 去掉后，盾山 vs 张飞的残差只有约 +2.5pp，而盾山 vs 元流之子_辅助
的残差约 +4.3pp。**接 runtime 应该优先用 `prior_residual_shrunk`，而不是 `prior`。**

## 4. 样例

同分路、`n≥500`、双向合并：

| 英雄 | 好打 | 难打 |
|---|---|---|
| 盾山（游走） | 空空儿 59.2% (613)、张飞 59.1% (1,839)、钟馗 58.6% (1,267) | 苏烈 49.5% (3,843)、太乙真人 49.0% (1,700)、刘邦 48.9% (1,246) |
| 敖隐（发育路） | 马可波罗 55.5% (758)、孙权 54.9% (957)、蚩奼 54.6% (2,053) | 孙尚香 46.9% (2,755)、鲁班七号 46.9% (1,521)、蒙犽 48.4% (960) |
| 海月（中路） | 王维 56.5% (1,312)、弈星 54.5% (609)、沈梦溪 53.8% (2,247) | 不知火舞 45.7% (584)、貂蝉 48.0% (729)、大乔 48.1% (1,415) |
| 裴擒虎（打野） | 心魔六耳 55.8% (699)、杨戬 53.7% (1,339)、澜 53.6% (560) | 阿古朵 45.9% (3,420)、露娜 47.6% (2,157)、典韦 47.3% (712) |
| 关羽（对抗路） | 司空震 55.5% (1,957)、亚瑟 55.3% (768)、狂铁 54.4% (1,853) | 蒙恬 46.9% (1,007)、马超 48.6% (1,447)、孙策 49.1% (642) |

`n≥1000` 里最一边倒的几对：

- 盾山 vs 张飞：59.1% / 40.9%（1,839）
- 大乔 vs 杨玉环：59.0% / 41.0%（1,220）
- 大乔 vs 沈梦溪：58.8% / 41.2%（2,753）
- 大乔 vs 王维：58.6% / 41.4%（1,527）
- 盾山 vs 钟馗：58.6% / 41.4%（1,267）

完整表见 [`reports/91m_matchups.md`](../reports/91m_matchups.md)；剔除英雄强度后的残差表见
[`reports/91m_matchups_residual.md`](../reports/91m_matchups_residual.md)。

## 4.1 跨分路：打野 × 四个位置

同分路之外，又抓了打野对四个位置的跨分路切片，全部正反双向：

| 对手位置 | 对手英雄 | 无向组合 | 有向请求 | 有对局 | n≥100 | n≥1000 | 中位 n |
|---|---:|---:|---:|---:|---:|---:|---:|
| 发育路 | 23 | 782 | 1,564 | 781 | 663 | 157 | 359 |
| 对抗路 | 33 | 1,122 | 2,230 | 1,047 | 802 | 153 | 273 |
| 中路 | 30 | 1,020 | 2,038 | 1,019 | 746 | 156 | 251 |
| 游走 | 29 | 986 | 1,972 | 986 | 722 | 136 | 230.5 |

合计 **7,804 次请求**：7,802 成功；2 条错误是李元芳 173 同时出现在打野/发育路两边，
接口不允许镜像对位，属预期。对抗路/中路的多分路英雄（马超、杨戬等）也跳过了镜像对位。

跨分路用同一个加性模型去掉英雄强度：

```text
logit(p_ja) = mu + s_j - t_a + r_ja
```

`r_ja` 才是“打野 J 对位置 A 英雄”的残差信号。四个位置合并后，KPL 常用打野样例（n≥500）：

| 打野 | 残差好打 | 残差难打 |
|---|---|---|
| 大司命 | 蚩奼/发育路 +5.0% (539)、嫦娥/中路 +4.4% (1,221)、刘邦/游走 +4.2% (655) | 关羽/对抗路 -4.2% (755)、小乔/中路 -3.2% (811)、百里守约/发育路 -2.9% (907) |
| 阿古朵 | 海月/中路 +6.6% (1,531)、嫦娥/中路 +5.2% (2,483)、百里守约/发育路 +4.8% (2,046) | 盾山/游走 -5.0% (1,258)、高渐离/中路 -4.3% (632)、大禹/游走 -3.8% (1,052) |
| 裴擒虎 | 杨戬/对抗路 +3.1% (612)、瑶/游走 +3.0% (777)、张良/游走 +2.9% (610) | 吕布/对抗路 -4.2% (520)、老夫子/对抗路 -3.4% (1,509)、姬小满/对抗路 -2.9% (1,266) |
| 铠 | 嫦娥/中路 +6.2% (1,419)、蚩奼/发育路 +4.3% (581)、戈娅/发育路 +3.9% (1,204) | 貂蝉/中路 -5.1% (505)、盾山/游走 -4.6% (813)、项羽/对抗路 -4.3% (1,014) |
| 杨戬 | 苍/发育路 +5.1% (619)、小乔/中路 +4.8% (814)、不知火舞/中路 +4.4% (540) | 艾琳/发育路 -6.6% (554)、沈梦溪/中路 -5.6% (1,332)、夏洛特/对抗路 -3.3% (594) |
| 镜 | 钟馗/游走 +5.0% (1,102)、弈星/中路 +4.7% (1,100)、赵怀真/游走 +3.8% (834) | 海月/中路 -4.7% (1,302)、马可波罗/发育路 -4.6% (618)、杨戬/对抗路 -3.7% (541) |

几个稳定模式：

- 刺客型打野（裴擒虎、铠、镜）普遍怕控制/阵地型对抗路（吕布、老夫子、项羽、马超），
  也怕高机动中路（貂蝉、海月）；
- 坦野/发育型打野（阿古朵、大司命）对嫦娥、海月、百里守约更稳，但怕盾山、大禹这类强开团游走；
- 同一对位的正反表符号一致，残差矩阵已验证。

注意：这是**队伍级**跨分路信号，不是纯对线；残差已经去掉双方英雄的边际强度，但仍受阵容、
版本和分路摇摆影响。分位置表见 [`reports/91m_cross_jungle_top.md`](../reports/91m_cross_jungle_top.md)、
[`reports/91m_cross_jungle_mid.md`](../reports/91m_cross_jungle_mid.md)、
[`reports/91m_cross_jungle_support.md`](../reports/91m_cross_jungle_support.md)、
[`reports/91m_cross_jungle_adc.md`](../reports/91m_cross_jungle_adc.md)；
四位置合并见 [`reports/91m_cross_jungle_summary.md`](../reports/91m_cross_jungle_summary.md)。

## 5. 与 Camp 关系先验的关系

把 91m 对位优势与 v14 的营地 `counter` 矩阵在重叠的同分路对上比较，
相关性接近 0（对抗路 48 对、中路 16 对；Pearson ≈ 0.00）。  
两者不是同一个信号：营地是“克制指数”，91m 是实际对局胜率；营地数据也稀疏，
不能拿它当 91m 的验证集。91m 是否真的能提升 BP，只能靠 forward 验证。

## 6. 脚本

```bash
# 全量抓取（支持断点续爬；约 4,366 次请求）
python -I scripts/fetch_91m_matchups.py --workers 3 --delay 0.2

# 只重建矩阵（不重新请求）
python -I scripts/fetch_91m_matchups.py --build-only

# 剔除英雄强度，得到对位残差
python -I scripts/build_matchup_residuals.py \
  --matrix data/processed/91m/matchup_matrix.npz --min-n 200

# 124 英雄先验
python -I scripts/build_matchup_prior.py

# Markdown 报告
python -I scripts/report_91m_matchups.py --min-n 200

# 跨分路：打野 × 四个位置
for spec in 1:top 2:mid 5:support; do
  cid=${spec%%:*}
  name=${spec##*:}
  python -I scripts/fetch_91m_cross_matchups.py --role-a 4 --role-b "$cid"
  python -I scripts/build_matchup_residuals.py \
    --matrix "data/processed/91m/cross_jungle_${name}.npz" --min-n 200
  python -I scripts/report_91m_cross_matchups.py \
    --residual "data/processed/91m/cross_jungle_${name}_residual.npz" \
    --pools "data/processed/91m/cross_jungle_${name}_raw/pools.json" \
    --out "reports/91m_cross_jungle_${name}.md" --min-n 500
done

# 四位置合并
python -I scripts/report_91m_cross_summary.py --min-n 500
```

### 产物

| 文件 | 内容 |
|---|---|
| `data/processed/91m/matchup_matrix.npz` | 同分路 5×135×135 原始/合并矩阵 |
| `data/processed/91m/matchup_matrix_residual.npz` | 同分路残差（剔除英雄强度） |
| `data/processed/91m/matchup_prior.npz` | 124 英雄先验（含残差字段） |
| `data/processed/91m/cross_jungle_{adc,top,mid,support}.npz` | 打野×四位置原始矩阵 |
| `data/processed/91m/cross_jungle_{adc,top,mid,support}_residual.npz` | 打野×四位置残差 |
| `reports/91m_matchups.md` | 同分路原始胜率表 |
| `reports/91m_matchups_residual.md` | 同分路残差表 |
| `reports/91m_cross_jungle_{adc,top,mid,support}.md` | 分位置跨分路残差表 |
| `reports/91m_cross_jungle_summary.md` | 四位置合并的“打野好打/难打”表 |
| `reports/91m_matchups.json` | 同分路覆盖率 |
| `reports/91m_cross_jungle_{adc,top,mid,support}.json` | 跨分路覆盖率 |

## 7. 边界

- **没有历史快照**：接口只返回当前窗口，无法回测 10 月；只能从抓取日开始积累。
- **是队伍胜率，不是纯对线胜率**：包含阵容、队友和选手影响；几千局平均后可用。
- **分边**：`win_rate` 是蓝方视角；`combined_win` 才是双向合并。
- **摇摆位**：同一英雄可能出现在多个分路，91m 的分路池与 KPL 实际分路不完全一致。
- **小样本**：冷门对位只有几十局，直接用会出现 100% / 0%；用 `prior_shrunk`。
- **跨分路是队伍级信号**：打野×四个位置的残差已经去掉双方英雄的边际强度，但仍受阵容、
  版本和分路摇摆影响，不能当纯对线克制。
- **镜像对位不可查**：同一英雄同时出现在两边会返回 500；本次 2 条错误是李元芳
  173 在打野/发育路两边，对抗路/中路的镜像组合已提前跳过。
- 原始 shard 可能包含重复行（本次抓取中断续跑导致），构建时按 `(cid, blue, red)` 去重。

## 8. 下一步

1. **每天 09:10 快照**：把当天矩阵存成 `matchup_matrix_YYYYMMDD.npz`，积累 2–4 周后做 forward 回测。
2. **接入 runtime**：在 Pick1/Pick2 和 Ban2 加 `alpha * prior_residual_shrunk`，默认关闭，先跑下一场正式比赛。
3. **继续扩展**：如果非打野组合也有价值，再抓对抗路↔发育路、中路↔游走等组合。
4. **验证**：用赛后结果做配对 bootstrap；不要用 10 月数据回测，因为当前快照包含 10 月之后的信息。
