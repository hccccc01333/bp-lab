# HoKDraftBench v0 — T10 Peak Anomaly Audit (internal)
# HoKDraftBench v0 — T10 大盘异常审计(内部)

> 状态 / Status: 仪器审计,**不是计分任务**。只发布聚合计数,原始行不进入公开包。
> 生成时间 / Generated: 2026-11-28T11:29:10.191028+00:00。

## 口径 / Scope

- 数据:`dapan_bp/data/processed/player_bp_peak.parquet`,真顺序 `global_order`。
- 审计项:重复 ban、双方重复 ban、镜像 pick、ban-pick 重叠、序列完整性、分数分层。
- 来源私有,发布状态 `TBD / 需确认`;协议 §4.10 要求异常单独审计。

## 结果 / Results

- 对局数 / games: **3063**
- 去重的多玩家视角重复行: **1520** (同一局被两个 source_user_id 各上报一次;不去重会伪造重复 ban 与 40/60 手局面)
- 含重复 ban 的对局: **2** (重复英雄事件 3);其中双方各 ban 一次: **2**
- 镜像 pick 对局: **0**
- ban 后又 pick 的对局: **0**
- 序列不完整对局(非 10 ban / 10 pick): **0**

| master score band | games | dup-ban | mirror pick | ban-pick overlap |
|---|---:|---:|---:|---:|
| 2000-2199 | 250 | 0 | 0 | 0 |
| 2200-2399 | 2401 | 2 | 0 | 0 |
| 2400+ | 412 | 0 | 0 | 0 |

## 读法 / Interpretation

- 去重后重复 ban / 镜像 pick 若为 0,说明 ranked 5 模板与动作空间约束一致;
  若非 0,需按 D6 状态机的 `allow_duplicate_bans` 口径单独处理,不得静默丢弃。
- **质量发现**:原始 parquet 有 74 局被两个玩家视角重复上报(1520 行),
  这是采样重复而非游戏规则;`PeakTaskBuilder` 已按 (game,hand,team,kind,hero) 去重。
- 与 `dapan_bp/reports/D6_state_machine.md` 的跨源证据并列报告:
  两套独立数据出现 2 局同英雄双方各 ban(hero 509/519),更像规则允许而非脏数据。

协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。
