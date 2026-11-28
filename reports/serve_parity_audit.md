# serve ↔ 离线 parity 审计（v35 pick）

> v25 时代靠修 time-features 白捡过 +2.6pp，所以每次加新特征都要查一次
> serve 端是不是真的用上了。这次查的是 v35 的五维队伍风格。

## 1. 三组测量

### ① 池抖动敏感度（`audit_serve_gap_pool_jitter.py`）

serve 与离线的 base 模型 argmax 有约 6% 不一致，会改变候选池。用随机丢一个候选模拟：

| 丢候选概率 | Top-3 | Δ |
|---:|---:|---:|
| 0（基线） | 47.27 | — |
| 2% | 47.22 | −0.05pp |
| **6%** | **47.18** | **−0.10pp** |
| 10% | 47.16 | −0.12pp |
| 20% | 46.89 | −0.38pp |

→ 6% 的池漂移只值 **0.1pp**，解释不了 v35 的 0.43pp 落差。

### ② 逐列特征 parity（`audit_feature_parity.py`）

用同一批决策分别走离线构造器与 `SelectorAssist._team_style_vec`，比较五列：

```
own_pref / opp_pref / diff / own_style_cos / opp_style_cos
20 行平均 |差| = 0.000000，最大 0.000000
```

→ **五列逐位一致**，风格特征在 serve 端没有构造偏差。

### ③ 队伍上下文注入

`verify_selector_runtime.py` 之前**没有**调用 `set_team_context`，导致十月 serve 验证时
风格特征全是 0（`team_style=True` 但无上下文）。补上后：

| | pick serve |
|---|---:|
| 未注入 | 47.33 |
| 注入后 | **47.39** |
| 离线 | 47.82 |

注入只补回 0.06pp。

## 2. 结论

- **没有发现新 bug**：风格特征在 serve 端逐位一致，上下文注入也已补齐；
- 残留的 0.43pp 由 base 模型顺序推理 vs 批量推理的差异（池抖动 + logits 均值差 0.042）造成，
  属于已知且无法在一次改动里消除的部分（v25 修完 time-features 后剩下的那 3-4pp 同源）；
- 也就是说：**v35 的离线 +0.55pp 是真实的特征增益，但 serve 端能兑现多少取决于 base 推理的稳定性**，
  当前兑现 ~0.15pp（v29np → v35 的 serve 差）。

## 3. 对部署的含义

- 如果要让风格特征的收益兑现，下一步应该修的是 **base 推理一致性**（顺序 vs 批量），
  而不是继续加特征；
- 在 base 推理差异存在的前提下，离线指标对线上收益是高估的，这解释了为什么
  所有"离线小正号"在 serve/forward 上都会缩水。

## 5. 逐列 parity：找到并修掉两个真 bug

把 serve 的候选特征矩阵 dump 出来、按 (match, game, step) 与离线行对齐（3,232 条），
逐列比 mean|diff|：

| 列 | 修复前 mean\|d\| |
|---|---:|
| **banrel** | **0.550** |
| **rel** | **0.162** |
| **meta** | **0.137** |
| za / zb | 0.034 / 0.046 |
| 其余（role/player/comp/cap） | ≤ 0.0002 |

根因：`relation_prior` 与 `ban_relation_prior` 的最后一步都是**数据集级 z-score**，
而 `freeze_selector_v25.py` 把 `norms` 存成了**这个已标准化张量的统计量**（按定义 0/1）。
serve 端于是对**原始**先验做 `(raw − 0)/1`，等于直接喂原始值：

```
raw rel  : mean +0.0289  std 0.1949      （训练时是 unit-variance）
raw banrel: mean +0.0654 std 0.2738
```

修复（`scripts/fix_relation_norms.py`）：从**未标准化**的先验重算常数并回写 checkpoint；
`freeze_selector_v29.py` 已改成同样口径，避免复发。

### 修复后

| 指标 | 修复前 | 修复 rel | **修复 banrel** |
|---|---:|---:|---:|
| argmax 一致率 | 0.930 | 0.987 | **1.000** |
| mean\|d\| | 0.048 | 0.012 | **0.0011** |
| top-5 重合 | 0.970 | 0.989 | **0.999** |
| pick1 一致率 | 0.866 | 0.999 | 0.999 |
| ban2 一致率 | 0.958 | 0.958 | **1.000** |

serve 端 Top-3 也随之上移：ban **52.06 → 52.61**（离线 52.97），pick 47.03（离线 47.27）。

同时修了测量工具本身：旧的 `--logit-diff` 直接拿缓存里的 `-1e9` 掩码减 serve 的实际值，
`mean|d|` 会读成 2.8e7——所以历史上记录的 "0.042" 是被污染的读数。

残留的 ban 0.36pp / pick 0.24pp 已不是特征问题（逐列差 ≤1e-4、argmax 全一致），
而是 serve 回放与离线求值的**决策子集**差异（3,232 / 3,300 匹配）。

## 6. 复现

```bash
python scripts/verify_selector_runtime.py --dump-features runs/serve_features.jsonl \
  --selector-ban runs/selector_v31raw_ens_ban.pt --selector-pick runs/selector_v29np_ens_pick.pt
python scripts/audit_full_feature_parity.py
python scripts/fix_relation_norms.py runs/selector_v31raw_ens_ban.pt runs/selector_v29np_ens_pick.pt
```
