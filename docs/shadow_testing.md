# Forward Testing：赛前冻结，赛后结算

> 目标：在**没开打**的比赛上做真正的 out-of-sample 验证，而不是赛后拿已经看过的数据回放。  
> 当前支持单局 5-Ban；BO7 全局 BP 的系列赛结算待接入。

---

## 1. 为什么需要冻结

如果赛后直接拿模型跑一遍，会有两个问题：

- 模型可能在比赛后更新过；
- 无法证明预测不是“看答案后编的”。

冻结包解决这两个问题：

- 记录 PPO/BC checkpoint、英雄表、源码的 SHA256；
- 记录生成时间；
- 把首 Ban 的 Top-3 和红方条件树写进 `sealed.json`；
- 整个包有一个 `sealed_sha256`。赛后任何改动都会导致校验失败。

---

## 2. 赛前：生成 sealed 包

```bash
python scripts/freeze_agent.py \
  --match-id 20261108_AG_vs_WB \
  --blue-team "成都AG超玩会" \
  --red-team "北京WB" \
  --match-date "2026-11-08"
```

输出：`runs/shadow/<match_id>/sealed.json`

包含：

- `model.ppo_sha256` / `model.bc_sha256`；
- `hero_table.sha256`；
- 如果使用大盘模式，`model.dapan.sha256` 与 segment/weight；
- `code.sha256`（环境/策略/冻结/结算脚本）；
- `predictions.blue_first_ban`：蓝方首 Ban Top-3；
- `predictions.red_first_ban_after`：蓝方首 Ban 每个可能英雄之后，红方首 Ban 的 Top-3（124 个分支）；
- `sealed_sha256`。

说明：

- 当前 agent 是**队伍无关**的，`--blue-team/--red-team` 只写入报告，不改变预测；
- 红方条件树是“如果蓝方这样 Ban，红方建议什么”，不是对红方首 Ban 的无条件预测；
- 要覆盖后续所有手，冻结的是**策略**，不是每一手的固定答案。

---

## 3. 赛后：录入 BP 并结算

### 方式 A：手写 BP JSON

```json
{
  "match_id": "20261108_AG_vs_WB",
  "actions": [
    {"side": "blue", "kind": "ban", "hero_id": 525},
    {"side": "red",  "kind": "ban", "hero_id": 509},
    {"side": "blue", "kind": "ban", "hero_id": 199},
    {"side": "red",  "kind": "ban", "hero_id": 156}
  ]
}
```

必须是完整的 20 手，顺序与 KPL 5-Ban 一致：

```text
B R B R → B R R B B R → R B R B R B → R B B R
```

结算：

```bash
python scripts/score_shadow.py \
  --sealed runs/shadow/20261108_AG_vs_WB/sealed.json \
  --bp-json runs/shadow/20261108_AG_vs_WB/bp.json
```

### 方式 B：回测已有对局（工具验证）

```bash
python scripts/score_shadow.py \
  --sealed runs/shadow/shadow_test_20260102/sealed.json \
  --battle-id 1373651472_28_1767342120 \
  --allow-code-drift
```

输出：`reports/shadow/<match_id>_score.json`

包含：

- `verified`：seal / PPO / BC / 代码 / 英雄表是否一致；
- `metrics`：Top-1、Top-3、LogLoss、MRR；
- `pick` / `ban` / `ban1` / `pick1` / `ban2` / `pick2`；
- `sealed_predictions`：首 Ban 是否命中、红方条件树排名；
- `steps`：每一手的实际英雄、预测排名、概率、Top-3。

---

## 4. 结果怎么读

| 指标 | 含义 | 建议 |
|---|---|---|
| 首 Ban Top-3 | 赛前写死的具体预测 | 最适合对外展示“真前瞻” |
| 总体 Top-3 | 冻结策略在真实局面里的合理率 | 主要看这个 |
| LogLoss / MRR | 概率质量，不只看命中 | 校准用 |
| Pick / Ban 分项 | agent 的强弱阶段 | Ban 强、首 Pick 弱 |
| 红方条件树 | 对对手首 Ban 的应对 | 看 rank 1/2/3 |

单场 20 手只能做 case study；10 场约 200 手，才能看 Top-3 的稳定区间；20–30 场再谈结论。

---

## 5. 边界

- **没有反事实**：不知道“按 agent 的 BP 打会不会赢”。这只证明判断质量，不证明胜率。
- 当前只支持单局 5-Ban；BO7 的全局 BP / 已用池 / 第 7 局盲选尚未接入结算。
- 模型是队伍无关的；要针对具体对手，需要额外的队伍先验适配器。
- 正式比赛实时辅助可能违反联盟设备/通信规则；本工具只做**赛前冻结 + 赛后复盘**，不介入比赛。
- 不要用已经包含在训练集里的 2026 对局来宣称 forward 效果；只认冻结之后的新比赛。

---

## 6. 工具冒烟测试

用 2026-01-02 的一场真实对局验证过：

- `verified` 全部为 `true`；
- 20 手完整回放；
- 首 Ban 具体预测未命中 Top-3；
- 红方条件树对实际红方首 Ban 命中 rank 2；
- 总体 Top-3 25%、LogLoss 3.798（单场，仅证明工具链路可用，不作效果结论）。

复现：

```bash
python scripts/freeze_agent.py --match-id shadow_test_20260102 \
  --blue-team "北京WB" --red-team "济南RW侠" --match-date "2026-01-02" --force
python scripts/score_shadow.py \
  --sealed runs/shadow/shadow_test_20260102/sealed.json \
  --battle-id 1373651472_28_1767342120
```
