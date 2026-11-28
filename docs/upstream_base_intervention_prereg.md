# 预注册协议：干预前移到 base 策略（2026-11-20）

> 状态：**预注册完成，尚未运行**。
> 对应「跨赛事分布鲁棒 BP 决策学习」缺口②：selector 实验只改了 ranker 头部权重，
> base logits / 候选池冻结；如果小赛事短板在候选生成阶段，头部干预根本碰不到。
> 本轮把同一机制前移到 base 策略训练，再在完全相同的 selector 评测上比较。

## 1. 问题与臂

在 selector 头部固定为 ERM（250 step、batch 256、seed 42/43）的前提下比较两种 base：

| 臂 | base 训练目标 | 说明 |
|---|---|---|
| **E** | 重训 seq BC，ERM | 控制「重训本身」 |
| **G** | 重训 seq BC，GroupBalance（赛事逆频率 `w_i=N/(G·n_g)`） | 纯粹的干预前移 |

已有冻结 base（F0）+ 头部 GroupBalance（F1）的结果作为背景，不重跑。

## 2. 固定条件

- base 配置：沿用 v12 的 `SeqDraftPolicy` 架构与超参（d_model=48、heads=4、layers=2、
  epochs=4、lr=2e-4、batch=16、rank_coef=0.2、hard_neg_k=10、test_start=2026-10-01）。
  本机缺 `prematch_games_raw.jsonl`，两臂都用空文件（无玩家嵌入），因此**不是部署 v12 同配置**；
  两臂共享该配置，内部对照有效，不写线上增益。
- seed：base 42/43；selector 头部 42/43。
- 冻结件：PPO、`logits9`、关系/meta 先验、hits、英雄表、候选池口径全部沿用现有缓存，
  只重算 `logits12` 并重建 rows（`base`/`wide` 池不读 hits，重算 hits 无意义）。
- selector 评测：v29np、ban=attn / pick=mlp、R 协议 5 cutoff、双 seed、250 step。

## 3. 判定

- 主对比 **G − E**，主指标 = R 最差赛事段 Top-3；
  规则同 [docs/selector_group_balance_protocol.md](selector_group_balance_protocol.md)：
  ≥4/5 正折且按 cutoff 聚类 bootstrap（5,000 次，seed 0）95% CI 下界 >0，
  且 overall Top-3 下降 ≤1pp。
- 次要：G − F0（相对冻结 base），用于区分「重训收益」与「GroupBalance 收益」。
  若 G−F0 为正但 G−E≈0，收益来自重训而非干预。
- 记录但**不进判定**：proper scores（NLL/Brier）、覆盖率（专家在候选池内比例）。

## 4. 边界

1. 本轮回答的是「机制前移是否有效」，不是部署收益；没有胜率证据。
2. 缓存产物约 400MB 且被 gitignore；写入新文件名（`_erm` / `_gb`），
  原 `selector_loto_cache.pt` / `rows.pt` 先备份，绝不覆盖。
3. 两臂都重训，因此即使 G−E 为零，也不能否定「换 base 本身」的作用；那是另一问题。
4. 不做多 base 超参搜索；负结果按预注册写 `no_evidence`。

## 5. 复现

```bash
# base 训练（E 臂去掉 --group-balance）
.venv_llm\\Scripts\\python.exe -I scripts/train_bc_seq.py \
  --test-start 2026-10-01 --epochs 4 --lr 2e-4 --batch-size 16 \
  --d-model 48 --heads 4 --layers 2 --rank-coef 0.2 --hard-neg-k 10 \
  --raw-games data/processed/_empty_prematch.jsonl \
  --time-context --patch-descriptors runs/agent_kpl_v12_patch/patch_descriptors.npz \
  --group-balance --seed 42 --out runs/bc_seq_v12gb42 --report reports/bc_seq_v12gb42.json --no-test
# 重建两份 cache/rows 后跑 selector（命令见 scripts/rebuild_base_cache.py 文档字符串）
```
