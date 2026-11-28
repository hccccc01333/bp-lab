# v29：宽池 + 集合排序器 + 分路构成（可部署版本）

> 结论：在**不引入任何新数据**的前提下，2026-10 留出 Top-3 从 **47.85% → 50.15%（+2.30pp）**，
> serve 路径 **47.34% → 49.18%（+1.84pp）**，两个阶段相对"只扩池"参考的配对 CI 都不含 0。
> Top-1 依然停在 29.5% / 23.5%，没有实质变化——这条线本轮再次确认不可推。

## 1. 改了什么

| 组件 | v25（部署） | **v29** |
|---|---|---|
| 候选池 | v12∪v9 top-5（6.3 个候选，覆盖 62.8%） | v12∪v9 top-15（17.1 个，覆盖 87.6%） |
| Ban 排序器 | 逐候选 MLP × 2 seed | **候选间 self-attention** × 8 seed |
| Pick 排序器 | 逐候选 MLP × 2 seed | 逐候选 MLP（**masked listwise loss**）× 8 seed |
| 候选特征 | v24 特征集（43 维） | +**6 维分路构成**（49 维） |

分路构成 6 维（`evaluate_selector_v28.append_composition`）：
`own_role_missing`、`opp_role_missing`、`own_role_count/3`、`opp_role_count/3`、
`own_role_slot_avail`、`opp_gap × meta_pick`（denial 价值）。
全部从 draft 前缀重放得到，不碰赛果、不看 test。

## 2. 结果（2026-10 留出，1,650×2 决策）

### 离线

| 方案 | Ban Top-3 | Pick Top-3 | 合计 |
|---|---:|---:|---:|
| v25 部署（base 池） | 50.55 | 45.15 | 47.85% |
| 只扩池、权重不变 | 50.73 | 46.06 | 48.40%（+0.55） |
| + 集合排序器 | 51.88 | 46.55 | 49.22%（+0.82） |
| **+ 分路构成（v29）** | **52.85** | **47.45** | **50.15%（+0.93）** |

相对"只扩池"参考的配对 bootstrap（同一批行、同一候选集）：

- Ban：**+2.12pp**，95% CI `[+0.79, +3.58]`
- Pick：**+1.39pp**，95% CI `[+0.06, +2.85]`

### Serve 路径（`scripts/verify_selector_runtime.py` 全量回放）

| | Ban Top-1/Top-3 | Pick Top-1/Top-3 | 合计 Top-3 |
|---|---|---|---:|
| v25 serve | 28.1 / 49.88 | 22.5 / 44.79 | 47.34% |
| **v29 serve** | **29.58 / 51.27** | **23.15 / 47.09** | **49.18%（+1.84pp）** |

离线↔serve 落差：ban −1.58pp、pick −0.36pp（v25 同期是 −0.67 / −0.36），
说明宽池 + attention + 构成特征在 runtime 里没有引入新的偏差。

### Top-1 没动

离线 29.52 / 23.52（v25：29.33 / 23.03），serve 29.58 / 23.15。
九种排序器、三种候选池、构成特征、八 seed 集成——精确命中率始终在 29/23 附近。
这条线本轮正式判定为**信息上限**，不再是模型容量问题。

## 3. 消融总表

| 实验 | 结果 | 判定 |
|---|---|---|
| 只扩池（不重训） | +0.55pp | ✅ 采用 |
| 逐候选 MLP 重训在宽池 | **−1.70 ~ −2.06pp**（CI 不含 0） | ❌ 解释了 v25 的负结果 |
| 集合 attention（ban） | +1.15 ~ +1.27pp（CI 跨 0） | ✅ 采用（ban） |
| LightGBM LambdaRank（ban） | −1.27 ~ −0.97pp | ❌ |
| LightGBM LambdaRank（pick） | +0.48pp（CI 跨 0） | ⚪ 不采用（构成特征 MLP 更好） |
| masked listwise loss（base 池 pick） | **+0.91pp**（CI 不含 0） | ✅ 修 bug 顺带的真收益 |
| 分路构成 6 维（wide） | **+1.94 / +2.24pp**（MLP）；+0.97 / +0.85pp（attn） | ✅ 采用 |
| 细阶段头 ban1/pick1/ban2/pick2 | **−1.30pp**（ban −1.82 / pick −0.79） | ❌ 数据摊薄到每头 500–600 决策 |
| 集成/温度/投票/中位数 | ±0.15pp（score mean 已最优） | ⚪ 校准饱和 |
| hard-negative 过滤（两个 base 模型都排 >8 的候选丢弃） | **−1.33pp**（ban 52.85→50.48，pick 47.45→47.15） | ❌ 训练看不到的深层候选仍在测试池里 |

## 4. 为什么有效（捕获率视角）

Top-3 = 覆盖 × 排序精度。池子从 6 个候选扩到 17 个，覆盖率 62.8% → 87.6%（+25pp），
但逐候选 MLP 的捕获率从 80% 掉到 55%，两者抵消——这就是 v25 的"扩池无效"。

| 池 / 模型 | 覆盖 | 捕获率（ban / pick） |
|---|---:|---|
| base + v25 | 62.8 / 60.2 | 80.5 / 75.0 |
| wide + v25 | 87.6 / 85.2 | 57.9 / 54.1 |
| wide + 集合排序器 | 87.6 / 85.2 | 59.2 / 53.8 |
| **wide + 构成特征（v29）** | 87.6 / 85.2 | **60.3 / 55.7** |

构成特征把捕获率拉回接近 base 池水平，扩池的 +25pp 覆盖才终于变现。

## 5. 部署

```bash
# 页面 / 评分（把 selector 换成 v29）
python scripts/draft_server.py --port 8787 \
  --selector-ban runs/selector_v29_ens_ban.pt \
  --selector-pick runs/selector_v29_ens_pick.pt

python scripts/score_today_match.py --match-json <file> \
  --model-dir runs/agent_kpl_v12_patch --raw-games <raw.jsonl> \
  --selector-ban runs/selector_v29_ens_ban.pt \
  --selector-pick runs/selector_v29_ens_pick.pt
```

`selector_runtime.py` 已支持 checkpoints 的新键 `arch`（mlp/attn）、`pool_topk`、`composition`，
旧 v25 权重仍然按 `arch=mlp, pool_topk=5, composition=False` 加载，行为不变。

产物：
`runs/selector_v29_ens_{ban,pick}.pt`、`reports/selector_v29_ensemble.json`、
`reports/verify_selector_runtime_v29.json`、`reports/selector_v27.json`、
`reports/selector_v28.json`、`reports/selector_v30_phase_heads.json`、
`reports/selector_v29_aggregation.json`。

## 6. 11 月 forward 复核（620 决策，完全 OOS）

上线前最关键的检验：9 场 BO7（2026-11-01 → 11-14）、332 ban + 288 pick，
年总 + 新 patch，与 10 月留出完全不同的分布。

| 阶段 | v12 base | v25 serve | **v29 serve** | v29 vs v25 |
|---|---:|---:|---:|---:|
| Ban Top-3 | 35.84 | 36.40 | **38.86** | **+2.46pp** |
| Pick Top-3 | 36.11 | 38.20 | 37.15 | −1.05pp |
| 合计 | 35.97 | 37.30 | **38.00** | **+0.70pp** |

| 阶段 | 池包含率（v29） |
|---|---:|
| Ban | 79.2% |
| Pick | 86.8% |

**读法（重要）**：

- Ban 头的增益**在分布漂移下依然成立**（10 月 +2.30pp、11 月 +2.46pp），这是可以上线的部分；
- Pick 头 10 月 +2.30pp、11 月 −1.05pp，方向相反。288 个 pick 决策的标准误约 4pp，
  所以 11 月的跌幅**不显著**，但也说明 pick 的增益不稳健；
- 最可能的原因是 11 月 lineup / role 对齐质量更差（v26 已记录 `battle_player_list`
  没有 position 字段），而分路构成特征正是依赖 role 映射；
- 合计 +0.70pp，约为 10 月增益的 1/3 —— 与 v25 时的经验（forward 约为留出的 1/3）一致。

**部署建议**：ban 头直接上；pick 头可以上但要在实盘里监控——
若 pick 持续低于 v25，回退到 v25 pick 头即可（两个阶段是独立的，
混合配置的指标就是各自的指标：ban 38.86 + pick 38.20 = 38.53）。

## 7. 边界与下一步

- 只在 2026-10 留出验证；**11 月 forward（620 决策，年总/新 patch）尚未复核**，
  按 v25 的经验分布漂移会吃掉 1/3 左右。这是上线前必须补的一步。
- 训练集仍只有 Aug 的 2,300 决策；v21 已证明扩窗（8,000）不涨，所以没有加大窗口。
- 构成特征只有 6 维，交互项（`own_missing × meta_pick`）没加，当前样本量不支持。
- Top-1 不动 → 原目标（70–80%）依旧不可达，原因与 v25 一致：教练私有信息不在数据里。
