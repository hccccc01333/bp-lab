# 当前部署权重（2026-11-18 晚更新）

## 权重

| 相位 | checkpoint | 说明 |
|---|---|---|
| ban | `runs/selector_v29_ens_ban.pt` | attn + 宽池 + 构成，**无能力特征**（从 v31raw 回退） |
| pick | `runs/selector_v29np_ens_pick.pt` | MLP + 宽池 + 构成，去玩家维度（不变） |

回退依据：LOTO 8 赛事 + forward-chain 6 折的全部证据都不支持能力特征有稳定收益，
详见 [docs/selector_loto_protocol.md](selector_loto_protocol.md) §8。

注意：仓库里**没有** `selector_v29np_ens_ban.pt`。"v29np" 只用于 pick 头；
无能力特征的 ban 头文件名是 `selector_v29_ens_ban.pt`。

以 v31raw 为"当前部署"默认值的分析脚本（ope_*、series_*、binding_score_prior、
evaluate_selector_calibration、evaluate_value_ab）已同步改为 v29 ban；
v3x 系列实验脚本里的 `--ref-ban/--v31-ban` 是实验对照，保持 v31raw 不动。

## 启动命令（部署即 CLI 参数，无中心配置文件）

```bash
python scripts/draft_server.py --port 8787 \
  --selector-ban runs/selector_v29_ens_ban.pt \
  --selector-pick runs/selector_v29np_ens_pick.pt

python scripts/score_today_match.py --match-json <file> \
  --model-dir runs/agent_kpl_v12_patch --raw-games <raw.jsonl> \
  --selector-ban runs/selector_v29_ens_ban.pt \
  --selector-pick runs/selector_v29np_ens_pick.pt
```

## 回退前后核对（同一套脚本、同一数据，2026-11-18）

| 检查 | 新部署（v29 / v29np） | 旧部署（v31raw / v29np） | 差 |
|---|---:|---:|---:|
| 10 月 serve 回放 ban Top-3 | 51.27 | 52.61 | −1.33pp |
| 10 月 serve 回放 pick Top-3 | 47.03 | 47.03 | 0.00 |
| 10 月 serve 合计 | **49.15** | **49.82** | −0.67pp |
| 11 月 forward ban Top-3（n=440） | 49.09 | 49.32 | −0.23pp |
| 11 月 forward pick Top-3（n=440） | 41.36 | 41.36 | 0.00 |
| 11 月 forward 合计 | **45.23** | **45.34** | −0.11pp |

11 月配对 bootstrap（按比赛聚类，8 场）：A−B = **+0.11pp，95% CI [−1.20, +1.82]**，
不显著。即**回退在样本外几乎零成本**。

### 关于历史上"11 月 +3.6pp"的修正

旧报告（`reports/selector_v31_capabilities.md`）里的 +3.6pp 来自 n=332 的早期
11 月归档。归档后来扩到 n=440（base Top-3 从 35.84% 变到 43.64%，比赛集不同），
在同一份新归档上重跑后差距只剩 **+0.23pp**。这与 LOTO 的判断一致：
那个 +3.6pp 是小样本方差，不是可复现的特征收益。

复现：

```bash
python scripts/verify_selector_runtime.py \
  --selector-ban runs/selector_v29_ens_ban.pt \
  --selector-pick runs/selector_v29np_ens_pick.pt \
  --out reports/verify_selector_runtime_v29_rollback.json
python scripts/forward_nov.py --history <archive> --pool \
  --selector-ban runs/selector_v29_ens_ban.pt \
  --selector-pick runs/selector_v29np_ens_pick.pt \
  --out reports/forward_selector_nov_v29_rollback.json
python scripts/compare_nov_deployments.py \
  --a reports/forward_selector_nov_current_check.json \
  --b reports/forward_selector_nov_v29_rollback.json
```
