# S9 — 序列对手模型 `seq_opponent_gru`：实现与契约验证记录

> 预注册：`docs/prereg_s9_sequence_opponent.md`。本文件只记录**机制/契约**验证，
> 不判定 H1–H4，不宣称任何胜率或决策质量增益。

## 1. 交付物与注册

| 项 | 值 |
|---|---|
| 新文件（唯一代码改动） | `src/kplbp/bench/algo_sequence_opponent.py` |
| 新文件（唯一文档改动） | `docs/bench_s9_sequence.md` |
| 注册名 | `seq_opponent_gru`（`@register`，import 时注册） |
| 签名 | `(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray` |
| `surrogate` | `True` |
| 输出后处理 | `legal_probs(scores, task.legal_mask)`：非法动作质量精确为 0，合法动作质量为正且和为 1 |
| 模型 | CPU GRU：联合 token 嵌入 32 / hidden 64 / 1 层；readout = `[h_T | used_flags] -> 64 -> tanh -> H` |
| 训练 | Adam, 10 epochs, batch 128, lr 3e-3, wd 1e-5；固定 seed；`torch.manual_seed` + RNG 状态恢复；推理与 fit 均 `set_num_threads(1)` 并恢复 |
| 缓存 | `ctx._s9_seq_opponent_cache`，按 seed 缓存；更早 cutoff 的任务触发重拟合 |
| 设备 | CPU only；无 CUDA 调用；不写任何模型文件 |

注册 caveat 含逐字要求的判定语：

> MECHANISM TEST ONLY: sequence supervised on reconstructed historical order, evaluated on real chronological forward order; NOT the deployed selector; no win-rate claim

runner 集成另行处理（本次未修改任何既有文件）：

```python
import kplbp.bench.algo_sequence_opponent  # noqa: F401  -- registers S9 scorer
```

## 2. 精确监督目标（supervision target）

对每个由 `cutoff` 之前历史对局重建出的决策 `t`，一条训练样本为：

- **输入**：`prefix_token_ids(t.state)` —— 当前局已发生的 `(phase, side, hero)` 时序 token，
  以 BOS 开头；`DraftState.sequence` 与 `picks/bans` 的应用顺序逐个消费得到；
  外加 `used_pool_flags(t.state, t.side)` —— 按英雄的 2×H 指示向量
  `[本方已用 | 对手已用]`（当前局 picks/bans ∪ fearless 跨局 `state.used(side)`）。
- **标签**：`t.expert_index`，即**当前行动方**在该步实际 pick/ban 的英雄下标。

即监督的是 **条件下一手动作** `P(next hero | 已观测时序前缀, 已用池)`。
历史归档只在每一步记录"轮到谁行动"的教练标签，**没有单独的、按阵营标注的
对手动作标签**，因此字面的"下一手对手动作"目标在 `ctx.builder.games` 中不可识别。
本模型因此是 next-token 动作模型：在部署语境下该分布可被读作"对手教练下一步可能
做什么"，但本 benchmark 中同一个 next-token 分布是对着行动方自己记录的专家动作
评分的。它**不是**估计出的对手策略，**不是** best response，**不是**部署的 selector。
训练标签与推理前缀使用完全相同的提取函数，不存在特征路径不一致。

## 3. 泄漏纪律

```
requested = min(ctx.train_cutoff[:10], lagged_snapshot_date(task.as_of_date, lag))
cutoff    = min(requested, "2026-09-01")       # benchmark 训练窗口硬上限
lag       = max(2, task.spec.snapshot_lag_days)
```

只用 `date_str < cutoff` 的对局（严格早于，绝不含同日）。本配置的
`train_cutoff=2026-09-01`、`as_of ∈ [2026-11-01, 2026-11-08]`，故 `requested = cutoff = 2026-09-01`，
第三道上限未生效；实测最大训练对局日期为 `2026-08-31`。历史顺序为项目
`build_sequence` 模板重建顺序；评测顺序为 2026-11 真实 `bp_list` 时序。

## 4. 验证设置（真实 forward 任务，非 synthetic）

```text
TaskBuilder(games_path="data/processed/games_with_nov.parquet")
TaskSpec(split="forward", bo=0, ban_count=0, as_of_date="2026-11-01", seed=42)  # 无 sample_limit
AlgorithmContext(train_cutoff="2026-09-01", builder=builder, ...)
```

- 决策数 **880**，系列赛 **8**，英雄动作空间 **133**；
- 任务 `as_of_date` 范围 `2026-11-01 .. 2026-11-08`；
- `validate_tasks` 违规数 **0**；
- 运行环境：Python 3.12.10 / torch 2.14.0+cpu / NumPy 2.5.3 / pandas 3.0.6，`torch.cuda.is_available() == False`。

## 5. 实测契约结果

| 检查 | 结果 |
|---|---|
| 输出 shape（880/880） | `(133,)`，错误数 **0** |
| 非法动作质量最大值 | **0.000000000000**（精确 0） |
| `abs(sum(p) - 1)` 最大值 | **0.000000000000**（浮点精度内） |
| 合法动作最小质量 | **3.132e-08**（> 0） |
| 非有限输出 | **0 / 880** |
| 首次决策耗时（含重建+拟合） | **23023.6 ms**（fit 18.535 s + build 4.46 s，仅一次） |
| 拟合规模 | 404 局 → 4000 重建决策；cutoff `2026-09-01`；最大前缀长度 20 |
| 暖机推理（879 决策） | mean **3.489 ms**，median **2.306 ms**，p95 **9.752 ms**，max **61.811 ms**（该次测量含额外对照工作） |
| 独立复跑推理（879 决策） | median **2.08 ms**，p95 **3.81 ms**，max **19.42 ms**，`>50ms` 计数 **0/879** |
| 同 ctx 重复调用最大差异 | **0.000e+00**（5 个抽样决策，bitwise 相同） |
| 全新 ctx（重新 fit）最大差异 | **0.000e+00**（5 个抽样决策，bitwise 相同） |
| 模型参数设备 | `cpu` |
| 注册项 `surrogate` | `True`；caveat 含上述逐字判定语 |

结论：shape / mask / normalization / determinism / CPU 契约全部满足；
典型推理耗时远低于 50 ms/decision。首次决策的 23 s 是一次性拟合开销（其它
拟合型算法在 runner 中同样把 fit 计入首个决策延迟），不是稳态推理延迟。
一次混合测量中出现 61.8 ms 的单点（独立复跑未复现，最大 19.4 ms），因此
**不宣称硬实时上界**，只报告"典型 < 50 ms"。

## 6. 本结果**不能**证明什么（明确边界）

1. **不能证明任何胜率 / 决策质量增益。** 本次只做契约与计时验证，没有运行
   `meta_prior` / `recent_window_prior` / `dron_opponent_embed` 对照，没有做
   880×4 seed、n-boot=5000、按系列赛聚类的 bootstrap，因此 **H1/H2/H3/H4 均未判定**。
   Top-3 / NLL 数值本报告一律没有测量，也没有隐含结论。
2. **不能证明序列结构带来增益。** 训练顺序是 `build_sequence` 模板重建顺序，
   评测顺序是真实 `bp_list` 时序，两者分布不同；本验证只证明接口正确，
   不证明这种迁移下的预测质量。
3. **不是对手策略模型。** 如 §2 所述，归档没有对手标签，监督目标是行动方的
   条件下一手 token；不能把它解释为"估计的对手策略"或"对手建模有效"的证据。
4. **不是部署 selector。** 没有 listwise selector、没有 91m/选手/关系特征、
   没有温度标定；`surrogate=True`。无法据此推断线上 `SelectorAssist` 的任何性质。
5. **统计效力有限。** 仅 44 局 / 8 个系列赛 / 单 seed 的契约检查；没有跨 seed
   置信区间，不能外推到其它赛事或时间窗。
6. **不证明实时 SLA。** 典型延迟 ~2–4 ms，但单次混合测量有 61.8 ms 离群点；
   不承诺所有决策都 < 50 ms。

## 7. 复现命令（验证脚本不落盘，未写任何其它文件）

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; $env:PYTHONPATH='src'
# 按 §4 构造 builder/spec/ctx，import kplbp.bench.algo_sequence_opponent，
# 逐决策调用 kplbp.bench.algorithms.run_algorithm('seq_opponent_gru', task, ctx) 即可。
```

除上述两个新文件外，本次未创建、修改或删除任何其它文件；工作区既有的未提交改动保持原样。
