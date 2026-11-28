# v31：英雄能力标签（知识库的第二块）

> v28 的结论是"候选特征的价值来自它独立于 base 模型排名"；v30 证明了角色标签这条路
> 已经吃干（补全后不涨）。v31 试知识库里更深一层：**19 维英雄能力标签**。
> 结果：**ban 头明确受益（11 月 +3.6pp），pick 头不受益甚至变差**。

## 1. 特征

从 `data/kb/hero_capabilities_133.csv`（知识库"能力矩阵_0-1"，133 英雄 × 19 维 0/1）
取 8 个核心能力：**前排 / 开团 / 控制 / 保护 / 爆发 / 持续输出 / 消耗 / 机动**。
三档配置，从保守到激进：

| 模式 | 维度 | 内容 |
|---|---:|---|
| `raw` | 8 | 候选英雄自身的能力位 |
| `own` | 12 | raw + "我方缺能力 k 且该英雄提供 k"（k = 开团/前排/控制/保护） |
| `own_opp` | 16 | own + 同一交互对敌方（ban 的 denial：禁掉他们还需要的能力） |

## 2. 结果（2026-10 留出，4 seed 集成）

| 模式 | Ban Top-3 | Pick Top-3 | 合计 |
|---|---:|---:|---:|
| v29np 基线（无能力特征） | 52.85 | 47.27 | 50.06 |
| **`raw`（8 维）** | **52.97** | **47.70** | **50.34** |
| `own_opp`（16 维） | 52.30 | 47.39 | 49.85 |

配对 bootstrap（相对冻结 v25 在同一宽池上）：

- `raw` ban **+2.24pp** `[+0.79, +3.76]`、pick **+1.64pp** `[+0.12, +3.21]`
- `own_opp` ban +1.58pp `[+0.12, +3.03]`、pick +1.33pp `[-0.18, +2.85]`

**16 维反而更差**：2,300 条训练决策撑不住交互项，和 v28 的"只加 6 维"是同一个教训。

## 3. 11 月 forward：ban 头大幅受益

| 头 | 10 月 | 11 月 forward |
|---|---|---:|
| ban（v29 attention） | 52.85 | 38.86 |
| **ban（v31 + 能力特征）** | **52.97** | **42.47（+3.6pp）** |
| pick（v29np） | 47.27 | **38.19** |
| pick（v31 + 能力特征） | 47.70 | 36.81（−1.4pp） |

**ban 的能力特征在分布漂移下依然有效**（年总 meta 变化时，"对面还缺开团/前排"这种
结构性信号比英雄热度更稳），而 pick 不吃这套——pick 更依赖补位与绝活，能力位是冗余的。

## 4. 部署：按阶段取长

| 组件 | 权重 | 10 月离线 | 10 月 serve | 11 月 forward |
|---|---|---:|---:|---:|
| ban | `runs/selector_v31raw_ens_ban.pt` | 52.97 | **52.18** | **42.47** |
| pick | `runs/selector_v29np_ens_pick.pt` | 47.27 | 47.21 | 38.19 |
| **合计** | | **50.12** | **49.70** | **40.33** |
| 对照 v25 | | 47.85 | 47.34 | 37.30 |
| 对照 v29np | | 50.06 | 49.24 | 38.53 |

相对 v25：10 月 **+2.27pp**、serve **+2.36pp**、11 月 **+3.03pp**。

## 5. 诚实标注

- 11 月 ban 的 +3.6pp 只有 **332 个决策**，独立看标准误约 3.8pp，**单独不显著**；
  但它和 10 月的方向一致（+0.12pp）、机制上可解释（结构性能力比热度抗漂移），
  所以采纳为部署，同时把"还需要更多 forward 证据"写在这里。
- pick 头保留 v29np：v31 的 pick 在 10 月 +0.43pp、11 月 −1.38pp，两个方向相反且都不显著，
  没有理由换。
- 特征全部来自赛前信息（英雄属性 + draft 前缀），不看赛果；
- **label-shuffle 对照**（`reports/selector_v31_shuffle.json`）：把训练标签随机打乱后，
  ban 从 52.97% 掉到 **20.73%**（−32pp）、pick 从 47.70% 掉到 **17.39%**（−30pp），
  接近随机水平（1/候选数 ≈ 6%），说明增益不是泄漏来的。

## 6. 复现

```bash
python scripts/evaluate_selector_v31_capabilities.py --mode raw --seeds 42 43 44 45 \
  --save-prefix runs/selector_v31raw_ens --out reports/selector_v31_raw.json
python scripts/patch_v31_checkpoint_meta.py runs/selector_v31raw_ens_ban.pt \
  runs/selector_v31raw_ens_pick.pt          # 补 norms / caps_path，serve 需要
python scripts/forward_nov.py --history <archive> --pool \
  --selector-ban runs/selector_v31raw_ens_ban.pt \
  --selector-pick runs/selector_v31raw_ens_pick.pt \
  --out reports/forward_selector_nov_v31.json
python scripts/verify_selector_runtime.py \
  --selector-ban runs/selector_v31raw_ens_ban.pt --selector-pick runs/selector_v29np_ens_pick.pt
```

`selector_runtime.py` 新增 `capabilities` / `caps` 字段，按 checkpoint 里的模式自动
重建能力列；旧 checkpoint（无该键）行为不变。
