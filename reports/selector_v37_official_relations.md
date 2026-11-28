# v31 交互重测 + v37 官网关系源（两条都是"10 月有、11 月无"）

## 一、v31 的 own/own_opp 重测（修复前缀索引后）

之前判定"16 维交互过拟合"是**错的**：`prefix_heroes` 存的是表内索引，
旧代码拿它当 hero_id 查能力表，8 个交互列恒为 0（退化成 raw 的重复列）。
修复后重跑（4 seed，2026-10 留出）：

| arm | 维度 | Ban | Pick |
|---|---:|---:|---:|
| `raw`（当前部署 ban） | 8 | **52.97** | — |
| `own` | 12 | 52.85 | **48.06** |
| `own_opp` | 16 | 52.12 | **48.24** |
| 部署 pick（v29np） | 6+8 | — | 47.27 |

- **pick 上交互特征确实有效**：48.06 / 48.24，比部署版高 **+0.79 / +0.97pp**；
- **ban 上仍然 raw 最好**，交互反而拖低（52.12–52.85 vs 52.97）。

### 但 11 月不迁移

用 `own_opp` pick 头跑 forward（880 决策）：

| 模型 | Ban | Pick | 合计 |
|---|---:|---:|---:|
| v25 | 46.14 | 40.68 | 43.41 |
| **部署（v31raw + v29np）** | **49.32** | **41.36** | **45.34** |
| v37oo（own_opp pick） | 49.32 | 40.68 | 45.00 |

`own_opp` 在 11 月 pick 反而 **−0.68pp**。**部署维持 ban=v31raw + pick=v29np。**

> 注：这轮数字是**关系先验尺度修复之后**重算的（v25/v31raw/v29np 全部重跑），
> 与更早的 46.60 不同源，不能直接比。

## 二、v37：官网 804 条关系作为第二个关系源

`data/kb/hero_relations_official.csv`：134 英雄 × {counters, countered_by, partner}
各 2 条，**带官方理由文字**。转成 counter/duo 矩阵（462 条克制边、448 条搭档边），
按表内顺序对齐，z-score 用全 split 统计量，追加 2 列（rel / banrel）。

| 头 | 结果 | 相对现有 |
|---|---:|---:|
| ban | 52.91 | **−0.06pp** CI `[-0.97,+0.91]` |
| pick | 47.88 | **+0.61pp** CI `[-0.06,+1.27]` |

**ban 完全无增量，pick 的 +0.61 不显著**，而且和上面 `own_opp` 一样是"10 月才有"的类型。
11 月没测（serve 端还不支持这两列）。

结论：官网关系表（设计意图）与营地关系表（实测共现）在模型里**高度冗余**，
不推荐单独接入。

## 三、这轮真正学到的事

连续四个特征方向（稀缺度、交换增强、队伍风格、官网关系、能力交互）都是同一个模式：

> **在 2026-10 上 +0.5~1.0pp，在 11 月年总/新 patch 上归零或转负。**

这说明 2,300 条训练决策 + 单一 10 月验证窗的组合，已经无法可靠区分"真信号"
和"对当期 meta 的过拟合"。继续加候选特征，只会产出更多"10 月有、11 月无"的结果。

真正能改变这个格局的只有两条：

1. **更大的训练窗口**（但 v21 已证明 7–8 月扩窗因漂移不涨）——除非做时间衰减/领域自适应；
2. **更少的自由度**（降维/正则/更小的候选池），而不是更多特征。

复现：

```bash
python scripts/evaluate_selector_v31_capabilities.py --mode own_opp --seeds 42 43 44 45
python scripts/evaluate_selector_v37_official_relations.py --arm official --seeds 42 43 44 45
python scripts/forward_nov.py --history <archive> --pool \
  --selector-ban runs/selector_v31raw_ens_ban.pt --selector-pick runs/selector_v29np_ens_pick.pt
```
