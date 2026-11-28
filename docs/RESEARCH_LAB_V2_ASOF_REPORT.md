# Benchmark V2：as-of 泄漏修复后的重新评测

> 口径与 V1 完全一致（清洗语料 `rework_tier_b`、test=2026-10、`full_legal_pool`、
> seed=42、160 手/臂、系列聚类 bootstrap），**唯一改变**是英雄 meta 率不再取
> 全历史 `heroes.parquet`，而是按决策日期重建：对日期 `d`，只用 `date <= d-2`
> 的比赛统计 pick/ban 率（滞后 ≥2 个快照）。实现见
> `research/datasets/lagged_features.py`，开关为 `--meta-rate-mode lagged`。

## 1. V1（泄漏）vs V2（as-of）

| 模型 | V1 Top-3 | V2 Top-3 | 变化 | V2 相对 A01 [95% CI] | V2 判定 |
| --- | ---: | ---: | ---: | --- | --- |
| A01 Frequency / Markov | 0.1250 | 0.0813 | **−4.38pp** | −0.0075 [-0.0666, +0.0534] | no_gain |
| A02 LightGBM Ranking | 0.2437 | **0.3000** | **+5.62pp** | **+0.2557 [+0.1731, +0.3476]** | supports_improvement |
| A03 Hero Embedding + Linear | 0.1313 | 0.1313 | 0 | +0.0508 [-0.0084, +0.1020] | no_gain |
| A04 Two-Tower | 0.0938 | 0.0938 | 0 | +0.0116 [-0.0420, +0.0685] | no_gain |
| A05 Transformer | 0.0750 | 0.0750 | 0 | +0.0018 [-0.0574, +0.0672] | no_gain |
| A06 v29np | — | — | — | — | pending_reproduction |

只有 A01 和 A02 的数值发生了变化：A01 大量依赖 meta 率先验，V1 因看到未来而
虚高；A02 在有监督特征中同样使用这类信号，V2 反而更强。A03–A05 在当前
160 手规模与特征配置下对这项修复不敏感（其中 A03 不直接消费 meta 率），
不能据此推断它们“天然无泄漏”。

**结论变化**：A02 相对 A01 的优势从 +13.0pp 扩大到 +25.57pp，CI 仍不跨 0。
也就是说，V1 低估了传统特征模型的真实竞争力，同时高估了简单频率基线。
这一发现本身 justify 了修复泄漏的成本。

## 2. 英雄重做污染的敏感性（V2 口径）

A01 同样做了“只改训练语料、评测决策完全相同”的对照：

| 训练语料（meta 率均为 as-of） | Top-3 |
| --- | ---: |
| `rework_tier_b`（清洗，2,450 局） | 0.08125 |
| `unfiltered`（未清洗，9,857 局） | 0.18125 |
| 差值 | **+0.1000** |

修复 as-of 泄漏后，脏训练数据造成的虚高从 V1 的 +5.62pp 上升到 **+10.0pp**。
两项缺陷不是互相抵消而是叠加的：都修正后，干净口径的数字才可用于决策。

## 3. 残余版本漂移（审计，不改判定）

新增 `research/datasets/versioning.py`，用 `hero_version_changes.parquet`
（1,534 条，含 21 条 `升级`）和 `patch_calendar.npz`（35 个版本）做只读审计：
在 V2 的 480 个训练/验证/测试决策中，涉及英雄有 **131 个“未来才发生大改动”的
槽位**、**156 个近 7 天内有改动的槽位**，平均距最近改动 4.14 个版本。

这说明 `rework_tier_b` 的“全局最后改动日期”还不够细——它避免了整局作废，
但决策上下文里仍有刚改版或即将改版的英雄。该审计只写入实验记录，
**不改变判定**，因为版本变动标签比重做台账噪声更大。逐英雄赛场版本有效区间
仍是 V3 工作项。

## 4. 状态与局限

- V2 归档：`reports/research_lab_v2/`；排行榜与对比报告已重新生成。
- 仍是单种子、160 手/臂的管线级规模；A02 的优势需要在更大样本、多种子、
  滚动切分与 2026-11 最终盲测上复验。
- A06 仍因缺少 `prematch_games_raw.jsonl` 与训练有效性证明而挂
  `pending_reproduction`；as-of 修复不适用于无法接线的部署模型。
- 所有 V1 数字保留在 `reports/research_lab/`，不覆盖，便于追溯“修复改变了什么”。

## 5. 运行方式

```bash
python -m research.cli run --ids A01 A02 A03 A04 A05 A06 \
  --sample 160 --meta-rate-mode lagged --out-dir reports/research_lab_v2
python -m research.cli compare --ids A01 A02 A03 A04 A05 A06 \
  --out-dir reports/research_lab_v2
```
