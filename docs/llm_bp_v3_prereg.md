# v41-LLM-v3 预注册子协议：结构化特征注入（特征 embedding 直注）

> 日期：2026-11-20。前序：[v2 结果](../reports/llm_bp_v2_result.md)（训练≈random-lora、特征打乱不掉，
> 证明 0.6B 无法从中文数字文本里读特征）。2026-11-20 选定本方向。
> 本文在任何 v3 训练开始前写定设计与判定，结果出来只按规则判定。

## 1. 假设与设计

**H2（表征瓶颈）**：v1/v2 失败的根因是"让 0.6B 从中文文本里读数字并做 17 选 1"。
若把 selector 的 44 维特征**绕过文本**，经独立投影层直接注入到候选字母的 token embedding，
模型就能用上强特征，Top-3 应显著高于随机并缩小与 selector 的差距。

**架构**：
- prompt 回到纯文本（v1 格式：状态 + `字母. 英雄名`，**无数值文本**），
  因为数值改由 embedding 注入。
- 每条记录携带 `feats`：该决策每个候选的 44 维向量 `[n_cand, 44]`（与 selector 缓存同源）。
- 新增 `feat_proj = nn.Sequential(LayerNorm(44), Linear(44→1024))`（可加 GELU + 第二层，
  以实测为准；记录在代码里）。把 `feats[c]` 投影后**加到候选字母 token 的 embedding 上**。
- 答案仍是字母 A–Q，loss 仍是答案位置交叉熵，评估仍是输出 logits mask 到 A–Q。
- 训练规模 10k×1ep（同 v2），test=20260004，batch4，lr1e-4。

**为什么有可能成**：selector 在同一 44 维上 Top-3=0.54，特征本身有强信号；
注入让 LLM 不必"读数字"，只需学会 attention 聚合已注入的向量——这是 Transformer 擅长的。

## 2. 对照臂（同一批决策）

1. selector（同 fold 重训 v29np）Top-3。
2. **v3-feat-inject**（本实验）Top-3。
3. **v3-random-proj**：随机初始化投影层 + 未训练 LoRA（同 prompt、同特征输入）——检验增益来自学习。
4. **v3-feat-shuffle**：把候选的 feats 在候选间打乱后重测——检验模型是否真用了注入特征。
5. 随机理论 3/17=0.176。

## 3. 判定规则（固定）

- **过拟合门槛**：训练 loss 不应→0 且 v3-trained 必须显著高于 v3-random-proj；
  若 trained ≈ random-proj，判"无判定力"，不得据此判 H2 真假。
- **H2 支持必要条件**（门槛通过后）：
  1. v3 Top-3 的 bootstrap 95% CI 下界 > 0.176（高于随机）；
  2. v3 Top-3 显著高于 v3-random-proj（配对 CI 下界 > 0）；
  3. v3 与 selector 的差距 < v2 的差距（~35pp），即差距明显缩小。
- **若 H2 不成立**（门槛通过但必要条件失败）：说明"表征不是瓶颈"，
  按 v41 §0 关闭 LLM 路线。
- **若门槛触发（无判定力）**：如实报告，不宣称成功也不宣称证伪，
  并明确指出下一步应改任务形式（打分/CoT）而非继续表征工程。

## 4. 必须先做的冒烟测试

- 确认 forward hook 在 gradient checkpointing 下正常注入、梯度回传到 feat_proj；
- 确认候选字母 token 位置定位准确（offset mapping 验证）；
- 确认显存不 OOM（4GB）。

## 5. 变更记录

- 2026-11-20：协议写定，训练未开始。任何代码 bug 修复须记录。
