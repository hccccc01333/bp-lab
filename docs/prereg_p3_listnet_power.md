# 预注册：ListNet vs Masked BC 大样本复验（结果前写定，轮 3）

> P1（600 决策/2 seed）结论：listwise 的 Top-3 Δ+1.9pp CI 跨 0，NLL 显著更差（+0.279）。
> 按 P1 kill criteria 该线"样本不足，列待复验"。本文件锁定复验方案。

---

## 1. 设置

- split=test，sample=1000/seed，seeds=42/43/44/45（共 4,000 决策）；
- 算法：`uniform_legal`, `recent_window_prior`, `masked_bc`, `listnet_hero_id`, `behavior_transformer`；
- 其余设置（标签、滞后、切分）与 P1 完全一致；n-boot=5000，按系列赛聚类；
- 输出 `reports/bench_p3_listnet_power/`。

## 2. 假设与判据

**H1**：`listnet_hero_id` 的 Top-3 高于 `masked_bc`（Δ CI 下界 > 0）。
**H2**：`listnet_hero_id` 的 NLL 不劣于 `masked_bc`（Δ CI 上界 ≤ 0）。
**H3**：`behavior_transformer` 的 Top-3 高于 `masked_bc`（Δ CI 下界 > 0）。

若 H1/H2/H3 全部失败 → **正式关闭 listwise / 原型混合路线**，
理由是"在 4,000 决策、4 seed 下仍无非劣证据"，而不是样本不足。
若仅 H1 成功而 H2 失败 → 记为"排序改善但校准更差"，只可用作候选重排器，需单独校准。

## 3. 边界

- 仍是代理模仿模型，不是部署 selector；Top-3 是与重建教练动作的一致率；
- 4 seed 是相关性而非独立样本，聚类 bootstrap 按系列赛处理。
