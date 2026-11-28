# v41 B0：容量判定

> 本文件早先的内容是 6-step 管线冒烟（不构成判定），已于 2026-11-19 晚替换。
> 完整 250-step / 1-seed 运行的终局判定见
> [draft_foundation_b0_conclusion.md](draft_foundation_b0_conclusion.md)。

## 终局

**FAIL**：LOTO L>S 仅 1/8（ban 与 pick 各），合并 Δ −1.63pp
[Bonferroni CI −3.06, −0.34]；forward 已完成 4 折 0/4，
合并 Δ −3.28pp [CI −3.51, −3.02]。
按预注册关闭更大模型 / Qwen LoRA / 蒸馏搜索整条路线，不进入 B1。

机器结果：`reports/draft_foundation_b0.json`（含 `summary` 合并统计）。
