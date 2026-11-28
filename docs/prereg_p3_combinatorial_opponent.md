# 预注册：P3 组合优化族与对手建模族（结果前写定，轮 3）

> 承接 P0（ILP 负）与 P1（搜索"信息优势"幻觉）。这两族在综述里是 P1/P2：
> 组合优化要回答"换更强求解器能否救回 ILP"；对手建模要回答"日志里有没有可利用的对手类型信号"。

---

## 1. 算法

**组合优化族**（`docs/survey_2021_2026/07_combinatorial.md`）：
- `cpsat_lineup`：CP-SAT 风格的整局阵容约束优化（无 OR-Tools 时用 `scipy.optimize.milp`
  或等价分支定界），目标仍为透明 proxy；与已有 `ilp_lineup` 受控对照，隔离求解器差异；
- `bwk_primal_dual`：Bandits with Knapsacks 的原始-对偶启发式，把 ban/pick 当作带资源约束的决策；
- `lazy_submodular_greedy`：带边际递减的惰性贪心，作为前两者的廉价下界。

**对手建模族**（`docs/survey_2021_2026/02_marl.md`）：
- `dron_opponent_embed`：从历史对手阵容 embedding 聚类出 K 个对手类型，条件化策略；
- `psro_lite_br`：对经验对手混合策略求最佳响应（单步元策略），不做在线 self-play。

所有新算法必须 `surrogate=True`，caveats 写明 proxy 输入、非部署 selector、非胜率宣称。

---

## 2. 设置

- split=test，sample=300，seeds=42/43，n-boot=5000；
- 固定对照：`uniform_legal`, `meta_prior`, `recent_window_prior`, `ilp_lineup`；
- 训练数据 `< min(train_cutoff, as_of−2d)`；CPU 每算法 fit ≤3min、推理 ≤50ms；
- 输出 `reports/bench_p3/`。

---

## 3. 假设

**H1（求解器）**：`cpsat_lineup` 的 Top-3 显著高于 `ilp_lineup`（Δ CI 下界 > 0）。
- 预期失败：P0 中 ILP 的输入是描述性 meta 系数，换求解器不改变信息量。
- 若 H1 失败 → 关闭"更强求解器"路线；若成功 → 先查是否只是节点预算差异。

**H2（对手信号）**：`dron_opponent_embed` 的 Top-3 显著高于 `meta_prior`。
- 项目已证教练指纹 Jaccard 0.12、门控 AUC 0.53–0.58，预期无显著信号；
- 若失败 → 关闭对手嵌入路线，理由为"对手类型不可辨识"，不是"算法不行"。

**H3（全局最强）**：本批所有算法 Top-3 与 NLL 不优于 `recent_window_prior`。
- 若双指标显著超过 → PROMISING，进入全量复验。

**H4（完整性）**：非法率=0、归一化误差<1e-8、时间预算达标、两 seed 同向。

## 4. 边界

- 所有指标是与（重建的）教练动作一致率；无可信价值/OPE；
- BwK 的资源约束为透明代理设定，不代表真实 BP 约束。
