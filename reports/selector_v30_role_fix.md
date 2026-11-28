# v30：接入赛训知识库的第一次尝试（角色补全 + 玩家特征消融）

> 外部《王者荣耀/KPL 赛训知识库》。本轮只动用了其中
> 最小的一块（133 英雄的角色标签），结论有两个：**一个是真 bug（11 月回退的元凶），
> 一个是负结果（角色补全不涨）**。

## 1. 知识库盘点（核对过 ID，不是猜测）

| 文件 | 内容 | 本轮用途 |
|---|---|---|
| `hero_role_labels.xlsx` | 133 英雄赛事标签、英雄分路候选（176 行）、**能力矩阵 0-1（19 维）**、5640 条带标签阵容、72 类战术骨架 | 用了角色标签；能力矩阵未用 |
| `hero_skill_effects.xlsx` | 542 条技能机制、80 类效果本体、16 条条件规则 | 未用 |
| `coaching_label_schema.xlsx` | 26 字段 / 183 标签值的赛训标注规范 | 未用 |
| `王者荣耀_KPL赛训英雄标签及逐局模板_2026-11.xlsx` | 同上精简版 + 逐局录入模板 | 未用 |
| `非KPL_BP_文字采集_104局胜负训练.csv` | 104 局（102 K甲），**无阵营、无 BP 顺序** | 不适用（见 §6） |

**英雄 ID/名称与 `data/processed/heroes.parquet` 133/133 完全一致，0 处不匹配**，
所以标签可以直接 join，不需要任何映射表。

## 2. 先挖出一个真缺陷

`heroes.parquet` 里 **30/133 个英雄 `role = unknown`**。历史 98,570 个 Pick 中
**6.56%**、85,734 个 Ban 中 **7.92%** 涉及这些英雄（周瑜 1,168 次、澜 911、兰陵王 730、
刘邦 531、明世隐 492、蔡文姬 487…）。

v28/v29 的分路构成特征正是靠这个映射算的：unknown 角色不贡献任何分路计数，
于是 `own_role_missing`、`opp_role_missing` 和 deny 项在这些决策上**系统性错误**。

修法：`scripts/patch_hero_roles.py` 只用知识库的"默认分路"补 unknown（88 个原本
已匹配的、12 个 KPL 非常规用法的一律不动），并写 `hero_role_patch.json` 作 provenance、
`heroes_before_role_patch.parquet` 作备份。

## 3. 结果

| 配置 | 10 月 Ban/Pick | 10 月合计 | 11 月 Ban/Pick | 11 月合计 |
|---|---|---:|---|---:|
| v25（当前部署） | 50.55 / 45.15 | 47.85 | 36.40 / 38.20 | 37.30 |
| v29（角色旧 + 带玩家 20 维） | 52.85 / 47.45 | 50.15 | 38.86 / 37.15 | 38.00 |
| **v29np（角色旧 + 去玩家维度）** | 52.85 / 47.27 | **50.06** | 38.86 / **38.19** | **38.53** |
| v30（角色补全 + 去玩家维度） | 52.85 / 47.21 | 50.03 | 37.95 / 37.85 | 37.90 |

10 月为 1,650×2 决策留出；11 月为 9 场 BO7 / 620 决策的 serve 路径 forward。

## 4. 结论一：11 月 pick 回退的元凶是玩家特征

`forward_nov.py` 的文件头自己写着：

> November lineups are not in the local raw archive (cutoff 2026-10-27), so
> **player ids fall back to the unknown-player embedding for every decision**.

也就是 11 月的 20 维玩家特征全是退化常数，而 pick 头吃的正是这些维度。
去掉后：10 月只掉 **0.09pp**（噪声，且 v21 早就发现选手特征无稳定增益），
11 月 pick **+1.04pp**（37.15 → 38.19，回到 v25 水平）。

这是本轮唯一"有明确机制解释"的改动，建议采纳。

## 5. 结论二：角色补全是中性偏负，不部署

10 月 −0.03pp、11 月 −0.63pp，两边都在噪声内（11 月 ban 只有 332 决策，标准误约 3.8pp），
但既然没有收益，就不该把外部标签引入训练分布：

- `data/processed/heroes.parquet` **已回滚**到补丁前（`heroes_before_role_patch.parquet`）；
- `scripts/patch_hero_roles.py` 与 `data/kb/hero_roles_133.csv` 保留，
  作为数据质量记录和后续可选输入。

顺带修了一个隐患：候选表缓存 `runs/selector_v27_rows.pt` 的 key 现在包含**角色表的签名**，
否则改完角色会静默复用旧的行（这次就差点踩到）。

## 6. 为什么不建议用那 104 局

`非KPL_BP_文字采集_104局胜负训练.csv` 的 `data_quality_flags` 自己是
**"蓝红方缺失 | 无可验证BP时序"**：没有阵营、没有逐手顺序。我们的 selector 需要动作序列，
胜率模型也已经证明非 KPL 阵容不迁移（营地 2000–2500 段位 2,166 局 → KPL 10 月 AUC **0.493**）。
104 局、无阵营、无顺序，训练价值接近零，最多当分布外抽查。

## 7. 部署结论与下一步

**部署 v29np**：ban 用 v29 attention 头（10 月 52.85 / 11 月 38.86），
pick 用去掉玩家维度的 MLP 头（10 月 47.27 / 11 月 38.19）。
合计 10 月 50.06%（vs 47.85）、11 月 38.53%（vs 37.30）。

serve 全量回放（1,650×2）：**ban 51.27 / pick 47.21（合计 49.24%）**，
对比 v25 的 serve 47.34% 是 **+1.90pp**。顺带一个好处：pick 的
离线↔serve 落差从 v29 的 0.36pp 缩到 **0.06pp**——去掉玩家维度后，
serve 端少了一整块容易和离线不一致的特征。

还没试的、同源的知识库信号：
1. **19 维能力矩阵**（前排/承伤/开团/反开/保护/控制/爆发/持续输出/消耗/机动/切入/清线/带线/续航/推进/支援/入侵/收割/团队增益）——
   这是 v28 那条"独立于 base 排名的候选特征"路线的自然延伸，预期 +0.5~1.5pp，
   但要把 2300 条训练样本的风险算进去，必须配打乱对照；
2. 542 技能机制表（控制类型/位移/护盾）——工程量最大、最不确定。

复现：

```bash
python scripts/patch_hero_roles.py --dry-run        # 看会改哪些英雄
python scripts/export_kb_hero_tables.py             # data/kb/*.csv
python scripts/freeze_selector_v29.py --only pick --pick-drop-player \
  --pool wide --composition 1 --out-prefix runs/selector_v29np_ens
python scripts/forward_nov.py --history <archive> --pool \
  --selector-ban runs/selector_v29_ens_ban.pt \
  --selector-pick runs/selector_v29np_ens_pick.pt \
  --out reports/forward_selector_nov_v29np.json
```
