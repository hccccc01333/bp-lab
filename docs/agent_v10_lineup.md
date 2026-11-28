# KPL BP Agent v10：Lineup / 选手英雄池 / 时间特征

> v10 是第一个把**双方 5 人 lineup、选手英雄池、时间漂移**接进序列模型的版本。  
> 10 月留出：Top-1 **24.42%** / Top-3 **42.73%**，比 v9 的 24.36% / 42.12% 高 **+0.61pp**。  
> 但配对 CI `[-0.36, 1.61]` 跨 0，**没有替换 v9 默认模型**。

---

## 1. 数据

| 数据 | 规模 |
|---|---:|
| 带双方 5 人 lineup 的 KPL 对局 | 3,465 局 |
| 选手词表 | 682 人 |
| 选手-英雄池来源 | 2024-10 至 2026-06 的 raw lineup / hero |
| 10 月留出 | 165 局 / 3,300 决策 |

选手池只使用 **2026-07-01 之前**的比赛，10 月完全干净。

---

## 2. 模型改动

在 v9 sequence policy 上增加：

1. **Lineup encoder**
   - 输入己方 5 人 + 对方 5 人；
   - 每个 token = player embedding + role embedding + hero-pool 向量 + own/opp segment；
   - 10 个 token 过 1 层 Transformer，再与 BP 序列 context 做 cross-attention。

2. **选手英雄池**
   - 每个选手的 124 维英雄使用分布；
   - `pool_proj` 投到 `d_model`，和 player/role 一起编码；
   - 不是外挂静态 logit bias，而是作为 token 参与 attention。

3. **时间特征**
   - 距 2024-10-01 的天数；
   - 月份 sin/cos；
   - 用于捕捉版本/赛季漂移。还没有显式 patch id。

4. **训练**
   - 从 v9-oct checkpoint 初始化；
   - 新增模块随机初始化，旧权重保留；
   - hard-negative ranking λ=0.2，4 epochs，lr=2e-4；
   - 双 seed 42/43。

---

## 3. 10 月留出

| 指标 | v9 | **v10** |
|---|---:|---:|
| Top-1 | 24.36% | **24.42%** |
| Top-3 | 42.12% | **42.73%** |
| 纯序列 Top-1 | 24.00% | **24.42%** |
| 纯序列 Top-3 | 41.58% | **42.12%** |
| Log loss | 3.099 | **3.044** |

配对 bootstrap（v10 − v9，融合 Top-3）：

```text
+0.61pp, 95% CI [-0.36, 1.61]
```

分阶段：

| 阶段 | v9 Top-3 | v10 Top-3 |
|---|---:|---:|
| 首轮 Ban | 63.94% | **65.61%** |
| 首轮 Pick | 42.22% | 42.32% |
| 二轮 Ban | 31.82% | **33.23%** |
| 二轮 Pick | 35.61% | 34.70% |

二轮 Ban 涨 1.4pp、首轮 Ban 涨 1.7pp，但二轮 Pick 掉了 0.9pp。

### 3.1 追加：as-of-date 近 20 局状态（负结果）

在 v10 基础上再加 7 个 point-in-time 特征：

```text
近 20 局胜率 / KDA / 英雄伤害占比 / 经济占比
英雄池熵 / 英雄数 / 样本量
```

10 月纯序列 Top-3：

| 模型 | Top-3 |
|---|---:|
| v9 | 41.58% |
| v10（静态池 + 时间） | **42.06%** |
| v10.1（再加近 20 局状态） | 41.27% |

近期状态特征反而让验证集变差，说明：

- 选手近 20 局状态噪声很大；
- 当前数据量下，模型更容易过拟合“最近谁赢了”；
- 需要更强的 shrinkage / 分层模型，而不是直接拼 7 个 scalar。

v10.1 不采纳。

### 3.2 追加：显式版本/英雄调整特征（负结果）

从营地公开接口 `/hero/getheroversionlist` 抓了 124 个英雄的版本改动：

- 1,534 条改动，2017-05 至 2026-11；
- 字段：`version`、`modifyTime`、`modifyLabel`（增强/降温/平衡/升级）、技能数值变化；
- 逐场特征：距上次调整天数、上次调整方向、近 60 天改动次数、距全局 patch 天数。

10 月纯序列：

| 模型 | Top-1 | Top-3 |
|---|---:|---:|
| v10（lineup + 静态池 + 月份） | 23.82% | **42.06%** |
| v10.2（再加真版本特征） | 22.73% | 41.73% |

版本特征让 Pick Top-3 升到 40.24%，但 Ban 掉得更多，整体下降。原因：

- 只是把 4 个标量拼到候选英雄特征，模型没有学会“版本变化 × 英雄 × 阵容”的交互；
- 3,465 局里真正跨版本的样本不够；
- `score_head` 输入维度变化，旧权重不能完全复用。

v10.2 不采纳。

### 3.3 追加：patch-specific adapter（新 patch 负结果）

从 1,534 条英雄改动日期聚类出 **35 个 patch 窗口**：

- 训练截止 9/30，只见过 patch 0–31；
- 10 月是 patch **32（10/02–10/14）和 33（10/15–10/27）**，完全没在训练里出现；
- 模型加 patch embedding + FiLM：`g = g * (1 + tanh(gamma)) + beta`，初始化恒等；
- 新 patch 在推理时回退到 patch 0（恒等），避免随机 embedding。

10 月纯序列：

| 模型 | Top-1 | Top-3 |
|---|---:|---:|
| v10（lineup + 时间） | 23.82% | **42.06%** |
| v11（patch adapter） | 23.58% | 41.91% |

训练集/验证 loss 从 2.6796 降到 2.6289，但 **新 patch 上没有泛化增益**。  
结论：**类别 patch embedding 只能记住见过的 patch；对全新 patch 无效。** 要适配新版本，必须用“英雄改动描述”或少量新 patch 对局做 few-shot adapter，而不是给 patch 一个 ID。

### 3.4 v12：patch descriptor FiLM（目前最强离线候选）

不再用 patch ID，改成逐日 point-in-time 描述向量：

- 124 个英雄槽：最近一次增强/削弱方向 × 改动项数 × 60 天衰减；
- 4 个全局项：近 30 天增强英雄数、削弱英雄数、改动总数、最大单英雄改动；
- FiLM 注入 global context，初始化恒等。

10 月（含全新 patch 32/33）：

| 模型 | Top-1 | Top-3 |
|---|---:|---:|
| v9 | 24.36% | 42.12% |
| v10 lineup | 24.42% | 42.73% |
| **v12 patch descriptor** | **24.97%** | **43.18%** |

- 比 v9：**+1.06pp Top-3**，配对 CI `[-0.03, 2.12]`，刚好跨 0；
- 比 v10：+0.45pp；
- 纯序列：24.06% / 42.91%。

v12 是当前最强离线候选（页面 lineup 接入见 3.6）；由于 CI 跨 0，v9 仍保留为无阵容/异常时的 fallback。

### 3.5 页面 lineup 接入（v12 已上线）

页面现在增加了“双方首发”输入：

- 蓝方 5 人 / 红方 5 人，逗号分隔；
- 默认填入最近一场 KPL 的双方阵容；
- 点“应用阵容”后，v12 的 lineup token、选手英雄池、patch descriptor 立即生效；
- 单局 / BO7 共用同一个 runtime。

启动命令：

```bash
python scripts/draft_server.py --port 8787 \
  --raw-games "<DATA_ROOT>\data\processed\prematch_games_raw.jsonl" \
  --patch-descriptors data/processed/patch_descriptors.npz
```

- 有 lineup 上下文时，页面默认用 **v12**；
- 不传 `--raw-games` 时，仍回退到 v9；
- v12 的验证指标是 10 月 **24.97% / 43.18%**，但配对 CI 刚好跨 0，页面仍保留 v9 fallback。

页面只是把 v12 接入交互；**没有把它包装成真实比赛胜率预测**。

全量部署版：

```text
runs/agent_kpl_v12_full/
  policy_seq.pt / policy_seq_s43.pt
  hero_meta.npz / patch_descriptors.npz / policy_ppo.pt
```

它由 v12 rolling checkpoint 在 **2024-10-01 → 2026-10-27 全量 5-ban 数据**上微调 1 epoch 得到；43.18% 是 rolling 模型的验证指标，全量模型没有 10 月之后的干净留出。全量模型在 10 月 in-sample 的 Top-3 为 44.76%，只用于确认没有崩，不能当验证指标。

冻结器已切到全量 v12：

```bash
python scripts/freeze_agent.py --match-id <id> \
  --raw-games "<raw.jsonl>" \
  --patch-descriptors data/processed/patch_descriptors.npz \
  --blue-lineup "A1,A2,A3,A4,A5" \
  --red-lineup "B1,B2,B3,B4,B5"
```

sealed 包会记录 lineup、player pool、patch descriptor；`score_shadow.py` 会恢复同一上下文再算 Top-1/Top-3。

### 3.6 BO7 选边接入

页面 BO7 已接入选边：

- 上一局败方：如果玩家是败方，页面弹出“选蓝/选红”；如果 Agent 是败方，Agent 使用**最近 100 次选边的多数派**（当前数据是蓝色，不再写死红色）；
- 3-3：先到 3 胜的队伍选边；玩家是选边方时页面提示，否则 Agent 默认选蓝；
- 服务端 `SeriesState` 支持 `choose_side()`；页面通过 `POST /api/side` 提交；
- 默认自动策略仍保留（`auto_side_choice=True`）给训练/旧调用方，页面用 `auto_side_choice=False` 走真实选择。

side-choice 基线（2026-10 测试，124 次）：

| 策略 | 准确率 |
|---|---:|
| 永远选红 | 35.5% |
| 永远选蓝 | 64.5% |
| logistic | 56.5% |
| 最近 100 次滚动多数派 | **65.0%** |

结论：选边是强阶段依赖的，不能写死红/蓝；先用滚动多数派，等有更多数据再训练条件模型。

### 3.7 candidate affinity / gating（负结果）

在 v12 上增加“候选英雄 × 己方/对方选手池”的 affinity：

- v13a：把 affinity 拼进 score head → 10 月 Top-3 **41.21%**（score head 被打乱）；
- v13b：改成零初始化 affinity bias，不动 score head → 验证 loss 2.617（更好），但 10 月 Top-3 **42.21%**，仍低于 v12 的 42.91%。

结论：简单 candidate affinity 会过拟合；选手池和阵容的交互需要分层 shrinkage / 更强正则，不能直接加 bias。v13 不采纳。

### 3.8 4-Ban 预训练（负结果）

- 2023–2024 4-Ban：2,358 局 / 36,828 决策；
- 4-Ban 预训练模型 val Top-1 17.5%；
- 回到 5-Ban 微调第 1 epoch：val Top-1 **15.9%**，而 v12 是 **24.7%**；
- 直接迁移明显负迁移，不采纳。

结论：4-Ban 的 BP 结构和 5-Ban 的阶段/动作语义差异太大，不能靠共享编码器直接迁移；需要单独的 ban-count token/阶段映射和更强的正则，暂不继续。

### 3.9 Pick-block 排列增强（未完成/初测负结果）

- 对同队连续 Pick 的内部顺序做随机排列，额外生成 1 份训练数据；
- 训练集从 57,980 扩到 115,960；
- 第 1 epoch val Top-1 **23.9%**，低于 v12 的 **24.7%**；
- 数据翻倍导致 CPU 每 epoch 过慢（约 10 分钟），未跑完 4 epoch。

结论：目前没有证据支持排列增强；不再用“复制数据”的方式做，后续如果继续应改成 batch 内在线排列或 set loss，而不是 2× 数据。

### 3.10 次级联赛比例实验：16.6% 是甜点

挑战者杯 5-Ban 已在训练集中（576 局，占 16.6%）。从 v12 初始化，分别用不同比例微调：

| 挑战者杯比例 | 10 月纯序列 Top-3 | 说明 |
|---:|---:|---|
| 0%（KPL-only） | 41.85% | 去掉挑战者杯，掉 1.06pp |
| **16.6%（当前全量）** | **42.91%** | 最好 |
| 33%（挑战者杯 2×） | 40.82% | 过采样，掉 2.09pp |

结论：

- 挑战者杯作为**少量辅助数据**有效；
- 去掉它变差，翻倍也更差；
- 当前 16.6% 左右是合理比例；
- K甲如果补，应该从 5–10% 开始，不能用 2× oversampling。

---

## 4. 试过但没采纳

- **8 epochs**：验证 loss 继续降，但 10 月纯序列 Top-3 掉到 41.42%，过拟合；
- **v9+v10 混合双模型**：Top-3 42.00–42.36%，没有超过 v10 双模型；
- **把 v10 设为页面默认**：未采用；最终用 v12 全量版上线，页面已支持双方 5 人 lineup。

---

## 5. 结论

v10/v12 证明：

- 选手/lineup 信息**不是完全没用**；v12 的 lineup + patch descriptor 到 **43.18%**；
- 但静态选手池、近 20 局状态、patch-ID、candidate affinity 都是负结果或弱结果；
- 真正有效的是：
  1. **逐日 patch descriptor + FiLM**（v12）；
  2. **页面 lineup 输入**；
  3. 二轮 Ban/Pick 仍是瓶颈，需要 series value / 更强交互。

页面默认使用 **v12 全量版**（`runs/agent_kpl_v12_full/`），v9 作为无 lineup 时的 fallback。

---

## 6. 复现

```bash
python scripts/train_bc_seq.py --test-start 2026-10-01 \
  --epochs 4 --patience 2 --lr 2e-4 --batch-size 16 \
  --d-model 48 --heads 4 --layers 2 --rank-coef 0.2 --hard-neg-k 10 \
  --raw-games "<DATA_ROOT>\data\processed\prematch_games_raw.jsonl" \
  --player-pool-cutoff 2026-07-01 --time-context --seed 42 \
  --init runs/bc_seq_v9a42/policy_seq.pt \
  --out runs/bc_seq_v10a42 --report reports/bc_seq_v10a42.json

python scripts/evaluate_oct_holdout.py \
  --new-dir runs/bc_seq_v10a42 \
  --new-seq2 runs/bc_seq_v10a43/policy_seq.pt \
  --raw-games "<DATA_ROOT>\data\processed\prematch_games_raw.jsonl" \
  --player-pool-cutoff 2026-07-01 \
  --ppo runs/agent_kpl_v9_final/policy_ppo.pt \
  --out reports/oct_v10a_ensemble.json
```

---

## 7. 边界

- 3,300 个决策，+0.61pp 不显著；
- 选手池是 cutoff 静态池，不是逐场 as-of-date 状态；
- 时间特征是月份代理，不是官方 patch；
- 页面没有 lineup 输入，v10 尚未上线；
- 这是专家动作一致性，不是比赛胜率。
