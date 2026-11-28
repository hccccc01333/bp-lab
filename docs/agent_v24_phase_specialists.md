# v24：Ban/Pick 分阶段 selector

> 不再用一个 selector 同时管 Ban/Pick，而是分开训练、分开验收。
> 2026-10 完全留出：Ban Top-3 **47.88% → 49.82%**，Pick Top-3
> **41.82% → 44.55%**；两个阶段都显著，但 Top-1 没有提升。

---

## 1. 设置

- 候选：v12（PPO+双序列+关系/91m meta）∪ v9（双序列）；
- 特征：v9/v12 z-score、rank、role、hero meta、阶段/侧、选手 pool/form；
- 训练：2026-08；验证：2026-09；测试：2026-10；
- 分阶段：
  - Ban1 + Ban2 训练一个 Ban selector；
  - Pick1 + Pick2 训练一个 Pick selector；
- 不使用 matchup 特征（v22 已证明当前 selector 无增量）。

## 2. 结果（2026-10）

### Ban

| 方案 | Top-1 | Top-3 |
|---|---:|---:|
| v12 + prior | 27.82% | 47.88% |
| **Ban selector** | **28.12%** | **49.82%** |
| no-player 消融 | 28.00% | 49.39% |
| 标签打乱 | 14.24% | 39.03% |
| 候选特征打乱 | 10.55% | 30.24% |

配对 bootstrap：Top-3 **+1.94pp，CI [+0.48, +3.33]**；Top-1 +0.30pp，CI 跨 0。

### Pick

| 方案 | Top-1 | Top-3 |
|---|---:|---:|
| v12 + prior | 22.73% | 41.82% |
| **Pick selector** | 22.24% | **44.55%** |
| no-player 消融 | 22.55% | 43.45% |
| 标签打乱 | 19.27% | 38.61% |
| 候选特征打乱 | 9.03% | 28.73% |

配对 bootstrap：Top-3 **+2.73pp，CI [+1.09, +4.30]**；Top-1 -0.48pp，CI 跨 0。


## 2.1 特征消融

去掉 priors/选手 form，只保留 v9/v12 排序、role、meta、阶段：

| 阶段 | 方案 | Top-1 | Top-3 |
|---|---|---:|---:|
| Ban | full selector | 28.12% | **49.82%** |
| Ban | simple selector | 28.12% | 48.00% |
| Pick | full selector | 22.24% | **44.55%** |
| Pick | simple selector | 22.00% | 43.33% |

所以 priors/选手特征确实有贡献，不能为了推理方便全部砍掉。  
下一步接年总时，必须把 meta/relation 先验和 lineup pool 一起搬进 runtime。

## 3. 合并

按 Ban/Pick 各 1,650 决策合并：

```text
Top-3 ≈ (49.82 + 44.55) / 2 = 47.18%
```

比全阶段 selector 的 46.3–46.8% 略高，而且 Ban 已经接近 50%。

## 4. 门控

仍然无效：Sep 选出的阈值到 Oct 不触发覆盖，gated 指标基本回退到 base。  
当前不建议用绝对 margin 门控。

## 5. 结论

- Ban/Pick 分开训练是有效的；
- Ban 是最接近“可用”的战场：**49.82% Top-3**；
- Pick 仍弱，但比全阶段 selector 高；
- 下一步：把 phase selector 接到年总评估/页面，用 11-07/11-08 做 forward；
- 年总目标：Ban 50%+、Pick 42%+。

## 6. 产物

```text
runs/selector_ban_oct.pt
runs/selector_pick_oct.pt
reports/selector_ban_oct.json
reports/selector_pick_oct.json
```
