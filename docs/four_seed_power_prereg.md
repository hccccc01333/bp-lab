# 预注册协议：4-seed 统计功效复核（2026-11-20）

> 状态：**预注册完成，尚未运行**。对应缺口⑥：首轮双 seed 已出现 seed42 正、seed43 复核失败，
> 说明 seed 间方差不可忽略；需要在不改任何协议的前提下补 seed 44/45。

## 1. 设计

- 两个平台各补 seed 44/45，均使用**完全相同**的超参、切分与指标：
  1. 浅层 `DraftPolicy`：`experiment_group_dro.py`，R+F，steps=2500，seed 44/45；
  2. selector：`experiment_selector_group_balance.py`，R+F，steps=250，seed 44/45。
- 已有 seed 42/43 结果不重跑；合并时按 fold/arm 对 4 个 seed 的逐决策 hit 先均值再配对。
  selector 报告已存 4 个 seed 的逐折均值，可直接合并。

## 2. 判定

- 主判定沿用各自协议的预注册规则；4 seed 不改变阈值（仍为 ≥4/5 正折、CI 下界 >0）。
- 新增**稳健性判定**：若 4 seed 合并后通过，但任一单 seed 单独不通过，
  记 `SEED_FRAGILE`，不得写「稳定正向」。
- CI 变窄只作为功效描述；禁止因为 CI 变窄而降低效应阈值。

## 3. 边界

1. 不新增 seed 后再挑最好的 2 个（那等于事后选择）。
2. 仍是教练动作一致率，不是胜率。
3. 若合并后仍 `no_evidence`，则给出可排除的效应上界（CI 上界），作为有界负结果。

## 4. 复现

```bash
.venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py --protocol both --seeds 44 \
  --steps 2500 --report reports/group_dro_results_s44.json
.venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py --protocol both --seeds 45 \
  --steps 2500 --report reports/group_dro_results_s45.json
.venv_llm\\Scripts\\python.exe -I scripts/experiment_selector_group_balance.py \
  --protocol both --seeds 44 45 --steps 250 --report reports/selector_group_balance_s4445.json
```
