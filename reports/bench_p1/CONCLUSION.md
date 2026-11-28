# P1 首批横评结论（按 `docs/prereg_p1_first_batch.md` 判定）

> 运行：`python -I scripts/bench_smoke.py --split test --sample 300 --seeds 42 43 --n-boot 5000 --out-dir reports/bench_p1`
> 输出：`bench_20261120T183306_1edd10ea.{json,csv}`；配对：`paired.json`（`scripts/analyze_bench_p1.py`）。
> 数据：2026-10 test，300 决策/seed × 2 seed = 600 决策；17 算法；runtime 996.3s。

## 1. 判定

**H1（ListNet vs masked BC，受控 loss 对照）：无证据（CI 跨 0）。**
- ΔTop-3 = +1.90pp，CI [−0.19, +4.13]，符号 11/6/24 → 不显著；
- ΔNLL = **+0.279**，CI [+0.198, +0.359]，符号 35/6/0 → listwise 的概率显著**更差**。
- 结论：本批数据下 listwise 目标既未带来显著排序增益，反而损害校准。与 80 决策烟测
  的方向一致（BC NLL 更低、ListNet Top-3 略高），但样本不足以下结论。
  **不关闭该线**：需更大样本 + 4 seed 复验后再判。

**H2（搜索机制 vs 静态 meta）：部分 PASS。**
- `one_step_rosmo`：ΔNLL = **−0.887**，CI [−0.949, −0.822]，41/41 负；ΔTop-3 = +11.07pp，CI [+8.47,+13.75] → PASS；
- `gumbel_mcts_lite`：ΔNLL = **−0.825**，CI [−0.882, −0.767]，41/41 负；ΔTop-3 = +8.65pp，CI [+6.37,+10.89] → PASS；
- `pimc_determinization`：ΔNLL = **+4.361**，CI [+4.023,+4.704]，41/41 正（灾难性）；Top-3 虽 +14.5pp 但 NLL 崩溃 → **FAIL**。
- **限定**：proxy value 未通过可信度门槛（`src/kplbp/search/proxy_value.py` 文件头）。
  这些是机制检验，不是"搜索提升 BP"。PIMC 的 NLL 崩溃与烟测发现的"投票分布熵 0.33、
  过度尖锐"一致——确定性化投票产生自信但错误的概率，不可部署。

**H3（约简博弈/均衡族 vs 近期窗口）：PASS（预期负结果，全线关闭）。**
- Top-3：RM+ −16.65pp、CFR+ −17.39pp、DCFR −18.25pp、QRE −17.31pp，CI 均完全为负；
- NLL：+2.73 ~ +3.10，CI 均完全为正；ECE 0.375–0.473（严重误校准）；
- 结论：在 10 英雄 / 4 层、meta-rate proxy 收益的约简博弈上求出的均衡策略，
  **不能迁移**到 100 英雄 / 20 手的教练动作预测。这与文献负结果（DRL 均衡方法未超 PPO）
  及项目既有结论同向。按 kill criteria 关闭当前形式的 CFR/ regret / QRE 路线。

**H4（守护：近期窗口仍最强）：PASS。**
- vs ROSMO：ΔTop-3 = +4.47pp，CI [+0.98,+8.23]；ΔNLL = −0.165，CI [−0.204,−0.126]；
- vs Gumbel：ΔTop-3 = +6.89pp，CI [+4.37,+9.73]；ΔNLL = −0.227，CI [−0.261,−0.190]；
- 结论：**没有任何 P1 算法在两个主指标上同时超过朴素近期窗口先验**。这是本批最重要的结论。

**附加观察**：PIMC 的 Top-1 比窗口先验高 +1.68pp（CI [−0.43,+4.02] 跨 0），但 Top-3 与 NLL
都不占优 —— 它偶尔选对第一手，但概率分布不可用；不构成部署理由。

## 2. 工业结论

1. **唯一值得保留的新信号是"一步正则化改进"（ROSMO）与轻量 Gumbel 搜索**：它们
   确实超过静态 meta，但**没有超过近期窗口频率先验**。因此仍不应把它们排到部署队列前面。
2. **均衡/后悔族在当前代理收益下无迁移价值**，关闭；除非先解决可信收益模型与全规模抽象，
   否则不再投入（这与 `docs/survey_2021_2026/README.md` 的 P2 判断一致）。
3. **PIMC 式确定性化投票会产出灾难性概率**，若未来做不完全信息搜索，必须改用
   后验加权而非多数投票，并单独做校准检验。
4. **ListNet 的 listwise 目标未显出优势**，但样本量太小（600 决策），按 kill criteria
   暂不关闭，列入"需更大样本复验"清单。

## 3. 边界

- 600 决策 / 2 seed / 41 系列赛 / 单一联赛；无 forward（2026-11 归档外）复验；
- 所有 P1 算法都是 surrogate 或 mechanism test，不是部署模型；
- 搜索类使用不可信 proxy value，均衡类使用 meta-rate proxy 收益 —— 结论只在这些输入下成立；
- "Top-3"是与教练动作的一致率，不是胜率；没有可信 OPE，不作实战提升宣称。
