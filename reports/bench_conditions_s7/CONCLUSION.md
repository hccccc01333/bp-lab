# S7：DRON 正信号归因 — 结论（按 `docs/prereg_conditions_s7.md` 判定）

> 600 决策 / 2 seed；原始 `bench_20261120T195829_6d79f437.*`，配对 `paired.json`。

## 1. 结果

| 算法 | Top-3 | NLL |
|---|---:|---:|
| `recent_window_prior` | 0.283 | 3.573 |
| `team_conditional_recent` | **0.290** | **3.559** |
| `dron_opponent_embed` | 0.158 | 4.255 |
| `meta_prior` | 0.127 | 4.618 |
| `team_conditional_prior` | 0.112 | 4.485 |

## 2. 判定

**H-S7a（增益是否只是队伍条件频率）：FAIL — 聚类不是多余的。**
- `team_conditional_prior` vs meta：ΔTop-3 = −2.26pp CI [−4.70,+0.03]（无增益），
  ΔNLL = −0.127 CI [−0.210,−0.034]（概率略好）；
- `dron_opponent_embed` vs `team_conditional_prior`：ΔTop-3 = **+5.40pp** CI [+2.76,+8.18]，
  ΔNLL = **−0.258** CI [−0.310,−0.207]。
→ 直接用队伍 ID 的条件频率**复现不出 DRON 的排序增益**。
增益来自 DRON 的潜在类型聚类/条件化方式，而非简单的队伍身份。这与
"对手类型不可辨识"的既有证据表面矛盾，可能的解释是：聚类捕捉的是**队伍风格的粗粒度分组**
（Jaccard 低说明细粒度指纹弱，但粗粒度分组仍可用）。该解释尚未验证。

**H-S7b（队伍条件 + 近期窗口）：PROMISING，进入大样本复验。**
- `team_conditional_recent` vs `recent_window_prior`：
  ΔTop-3 = **+0.86pp** CI [+0.0000,+0.0191]（下界恰为 0，临界）；
  ΔNLL = **−0.0142** CI [−0.0272,−0.0036]（显著）。
→ 这是本项目首次出现"可能超过冠军基线"的信号，但幅度极小；
已按预注册启动 `docs/prereg_s7_confirm.md` 的全量 4-seed 复验。

**H-S7c（机制）：PASS。** 队伍映射覆盖率足够，非法动作 0，最慢 6.8ms/决策。

## 3. 诚实边界

- 若复验不显著，本轮的 +0.86pp 就是小样本假阳性，必须关闭该线；
- 队伍 ID 来自日志，真实部署需先识别对手，成本未计；
- 一致率非胜率，代理模型，不外推。
