# 实验 A 结果：Draft Value 可信度检验

> 自动判定：**NO-GO: 不启动 B/C，转样本积累 + 教练盲评**

固定验证集：188 局 / 56 个大场，2026-06-19 ~ 2026-10-16。
集合规格见 [docs/value_credibility_protocol.md](docs/value_credibility_protocol.md)，构建审计见 `reports/v12_draft_curves.json`。

## 1. 仪器自检

| 检查 | 值 | 读法 |
|---|---:|---|
| AUC(f=样本外赛前LR → 最终胜负, camp 视角) | 0.7084 | 赛前强度有效 |
| AUC(p8 → 最终胜负) | 0.9633 | V12 早期优势是干净的标签源 |
| corr(F, z) | +0.3480 | 方向应为正 |
| 基线 R²(F → z) | 0.1211 | g 需要解释的是剩余部分 |

## 2. 预注册指标（OOF，按大场分组）

| g | dim | ΔR² | partial r | cluster 95% CI | fold sign | shuffle p95 | 判定 |
|---|--:|--:|--:|---|---|--:|---|
| g_hero | 89 | -0.0026 | +0.039 | [-0.0284, +0.0232] | 3/5 | +0.0144 | FAIL |
| g_struct | 15 | -0.2174 | -0.168 | [-0.4045, -0.0665] | 0/5 | -0.0179 | FAIL |
| g_meta | 3 | -0.0061 | +0.069 | [-0.0643, +0.0550] | 3/5 | +0.0052 | FAIL |

通过门槛（全部同时满足）：ΔR² > 0.02、partial r > 0.15、cluster bootstrap 95% CI 下界 > 0、shuffle p95 < 实际 ΔR²、fold sign ≥ 4/5。

## 3. 结论口径

**没有任何预设的 `g` 通过全部门槛 → 不启动实验 B / C，不扩大搜索算力。**

这与 [docs/eval_ope_conclusion.md](eval_ope_conclusion.md) 的结论同源：在缺少可信 outcome / value 模型时，搜索只会更高效地优化错误目标。
按协议只记为“当前固定集上**未观察到**可用的代理价值排序”，**不是证明阵容无用**。后续两条路线：

1. 扩大有 minute 快照的样本（每日 live capture，目标 500–1000 局），再重跑本协议；
2. 用 [docs/coach_blind_eval.md](coach_blind_eval.md) 的盲评工具做独立人类评估。

## 4. 限制

- 固定集只有约 200 局 / 60 个大场，cluster CI 与 shuffle 对照是必需的防噪声控制；
- `g_hero` 用完整 10 人阵容，是赛后终态，不是 BP 前缀；通过也只说明排序尺子可用，不说明搜索一定超过教练；
- `g_meta` 使用 91m 快照，仅作对照，不视为可部署特征；
- 本协议不评估 Top-k，也不评估 OPE（后者已证明不可行）。
