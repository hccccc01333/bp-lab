# selector 训练窗口长度扫描（协议 §预注册）

> 协议：[selector_window_sweep_protocol.md](../docs/selector_window_sweep_protocol.md)。固定 base cache（fullhist）、固定 test=2026-10；唯一变量是训练窗口起点（结束统一 2026-08-01）。
> 研究性窗口选择，不是部署变更；如正向仍需 11 月 forward OOS 重新冻结验证。

## pick 阶段

| 窗口 | n_train | Top-1 | Top-3 | ΔTop-3 vs M1 | 配对 95% CI | Δ vs FULL |
|---|---:|---:|---:|---:|---|---:|
| M1 1 个月（近期对照） | 2,800 | 23.39% | 44.97% | +0.00pp | [+0.00, +0.00]pp | +1.88pp |
| M2 2 个月（主） | 3,910 | 23.21% | 44.79% | -0.18pp | [-0.76, +0.33]pp | +1.70pp |
| M3 3 个月 | 5,020 | 23.30% | 44.00% | -0.97pp | [-1.70, -0.24]pp | +0.91pp |
| M6 6 个月 | 9,290 | 23.33% | 43.58% | -1.39pp | [-2.27, -0.48]pp | +0.48pp |
| FULL 全历史 | 30,510 | 23.09% | 43.09% | -1.88pp | [-2.82, -0.88]pp | +0.00pp |

- **主对比 M2 − M1**：-0.18pp，95% CI [-0.76, +0.33]pp → **no_evidence**。

## ban 阶段

| 窗口 | n_train | Top-1 | Top-3 | ΔTop-3 vs M1 | 配对 95% CI | Δ vs FULL |
|---|---:|---:|---:|---:|---|---:|
| M1 1 个月（近期对照） | 2,800 | 28.03% | 50.33% | +0.00pp | [+0.00, +0.00]pp | +1.03pp |
| M2 2 个月（主） | 3,910 | 27.97% | 50.55% | +0.21pp | [-0.45, +0.91]pp | +1.24pp |
| M3 3 个月 | 5,020 | 28.27% | 50.73% | +0.39pp | [-0.36, +1.15]pp | +1.42pp |
| M6 6 个月 | 9,290 | 27.94% | 49.15% | -1.18pp | [-2.03, -0.30]pp | -0.15pp |
| FULL 全历史 | 12,000 | 27.88% | 49.30% | -1.03pp | [-1.97, -0.12]pp | +0.00pp |

- **主对比 M2 − M1**：+0.21pp，95% CI [-0.45, +0.91]pp → **no_evidence**。

## 综合判定

- 两阶段主对比 M2 − M1 都没有正向证据：pick −0.18pp [−0.76,+0.33]、ban +0.21pp [−0.45,+0.91]。1–3 个月的短窗口都在同一噪声带内。
- 长窗口（6 个月 / 全历史）在两阶段**一致显著更差**：pick −1.39 / −1.88pp，ban −1.18 / −1.03pp（CI 上界均 <0）。ban 全历史臂 0.4930 接近既有消融的 0.4909。
- **落地结论：不改 checkpoint。** 当前部署的 1 个月窗口已经处在最优 plateau；再加 1–2 个月数据没有可靠增益。若要继续挖窗口红利，应换机制（指数时间衰减 / patch 对齐窗口），而不是简单拉长连续窗口；且需在 11 月 forward OOS 重新冻结验证。

## 边界

- M1 的窗口结束日是 2026-08-01，与已部署 v29np 的 8 月窗口等长但不同月；M1 是等长近期对照，不是部署分数复现。
- 配对差用 v27 的决策级 bootstrap（既有消融口径）；10 月单一 test，正向也只是研究证据。
- 本机无 `prematch_games_raw.jsonl`；v29np 的 `drop_player` 使空玩家上下文与真实上下文等价（协议 §4 3b）。

## 复现

```powershell
New-Item -ItemType File -Force -Path .tmp_empty_prematch.jsonl | Out-Null
$env:PY_SITE_PACKAGES='${PYTHON_SITE_PACKAGES}'
.venv_llm\Scripts\python.exe scripts/experiment_selector_window_sweep.py --phases pick --raw-games .tmp_empty_prematch.jsonl
.venv_llm\Scripts\python.exe scripts/experiment_selector_window_sweep.py --phases ban --raw-games .tmp_empty_prematch.jsonl --max-train 12000
python -I scripts/report_selector_window_sweep.py
```