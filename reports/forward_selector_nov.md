# Forward 验收：修复后 serve 路径 × 11 月比赛（620 决策）

> 数据：官方档案 9 场 BO7（2026110101–2026111401），每场全 BP，共 620 决策。
> 11 月对 selector（8 月训练 / 9 月验证 / 10 月测试）是完全 OOS。

## 结果（serve 路径，time-features 修复后）

| 阶段 | n | base Top-1/3 | **selector Top-1/3** | 池包含率 |
|---|---:|---|---|---:|
| Ban | 332 | 19.9% / 35.8% | 17.8% / **36.4%** | 74.7% |
| Pick | 288 | 16.0% / 35.8% | 16.7% / **38.2%** | 82.6% |
| 合计 | 620 | 18.0% / 35.8% | 17.3% / **37.3%** | 78.5% |

## 验收记分卡（改写目标）

| 标准 | 目标 | 实测 | 判定 |
|---|---|---|---|
| serve selector Ban Top-3 | ≥50% | 36.4% | ✗ |
| serve selector Pick Top-3 | ≥45% | 38.2% | ✗ |
| 池包含率 | ≥90% | 74.7% / 82.6% | ✗ |
| forward ≥300 决策 | ≥300 | 620 | ✓ |

## 与已知基准的一致性

数字与 11 月已有基准同族，不是管线退化：无策盲测（10 局/160 决策）v12 full
Top-3 31.9%、v9 38.1%；本 forward base 35.8%、selector 37.3%。
年总分布漂移（新 patch、BO7 藏招）在 finals 报告中已有记录（41.25% vs 常规赛
44.85%）。

## 差距归因（按可信度排序）

1. **11 月分布漂移**：年总/新 patch，所有模型都掉（离线年总 41.25% vs 常规赛
   44.85%，本 serve 35.8%）；
2. **11 月 lineup 数据缺口**：raw jsonl 止于 10-27，11 月阵容靠比赛 JSON 现场
   打包，role 字段对齐弱于离线管线；
3. serve 池未含先验源（10 月 oracle 90.7% 含 meta/关系/camp top-5，本 forward
   池 = top-15 ∪ 采样）；
4. selector 未用 10 月数据重训（当前训练止于 8 月）。

## 下一步（按杠杆排序）

1. selector 重训：训练窗 9-10 月（含 v9/v12 的 10 月 rolling 更新）；
2. 11 月阵容/role 对齐（battle_player_list 的 position 字段核对）；
3. serve 池补先验源；
4. 剩余 7% argmax 差异分阶段归因。

复现：`python scripts/forward_nov.py --history "<DATA_ROOT>/data/history" --pool`

## v26 复核（2026-11-13）

三项改进一起复核：selector 重训（9 月+10 月上半训练 / 10 月下半验证）、
role 对齐（battle_player_list 无 position 字段，改用历史 lineups 的 role_map）、
池补先验源（meta/关系/camp top-5）。

| 指标（620 决策） | v25 | **v26** | 变化 |
|---|---:|---:|---:|
| Ban selector Top-3 | 36.4% | 34.9% | −1.5pp |
| Pick selector Top-3 | 38.2% | 36.8% | −1.4pp |
| Ban 池包含率 | 74.7% | **79.2%** | +4.5pp |
| Pick 池包含率 | 82.6% | **86.8%** | +4.2pp |

- **重训无转化收益**：9-10 月窗训练的 selector 在 11 月（年总/新 patch）上反而
  略差——差距不是训练窗问题，是分布迁移 + 信息上限；
- **池包含率 +4pp 来自先验源**，pick 86.8% 接近 90%，ban 79.2% 仍远——
  年总分布上即便宽池也不含教练动作 90%（ban1 除外）；
- **部署维持 v25**（runs/selector_v25_ens_*.pt），池展示建议含先验源；
- 结论强化：Top-3 90-95 / Top-1 70-80 在年总分布上不可达，与完成度审计一致。

复现：`python scripts/forward_nov.py --history <archive> --pool --selector-ban runs/selector_v26_ens_ban.pt --selector-pick runs/selector_v26_ens_pick.pt --out reports/forward_selector_nov_v26.json`
