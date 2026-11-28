# Qwen3-0.6B + LoRA 受限候选 BP 模型：第一轮实验报告（负面结果）

> 日期：2026-11-20。环境：`GTX 1650 4GB` + CUDA torch 2.14.0+cu130 + transformers 5.17 / peft 0.21.3。
> 代码：`scripts/build_llm_bp_dataset.py`、`scripts/train_llm_bp_lora.py`、`scripts/evaluate_llm_bp.py`、`scripts/diagnose_llm_bp.py`。
> 数据：`data/processed/llm_bp_dataset.jsonl`（53,290 条）。权重：`runs/llm_bp_3k/`（LoRA adapter）。
> 结果文件：`reports/llm_bp_vs_selector.json`、`runs/llm_bp_3k/metrics.json`。

## 0. 一句话判定

**在当前设计下（Qwen3-0.6B + LoRA + 裸状态文本 + 单字母候选答案 + 3k 训练样本），
LLM 路线不成立**：受限解码 Top-3 在 held-out 赛事上只有 0.163（ban）/0.147（pick），
**低于随机基线 0.176**，落后同批决策上重训的 selector 约 **35 个百分点**。
训练最充分的模型甚至略差于未训练的随机 LoRA——**没有学到可泛化的信号**。

这与 [v41 预注册协议](../docs/agent_v41_draft_foundation.md) §0 的预判一致：
"B0 失败则上语言模型路线关闭"。本轮是"上语言模型"的直接检验，结果为负。

## 1. 实验设计（用户 2026-11-19 确认）

- **任务**：受限候选决策——输入 BP 状态的中文文本 + 合法候选列表（A–Q 字母 + 英雄中文名），
  模型只输出一个字母；推理时把 logits mask 到 A–Q，保证答案合法。
- **候选池**：复用 LOTO wide 池（`runs/selector_loto_rows.pt`，v9/v12 base top-15 union），
  与部署 selector 完全同源。专家动作不在池中的 3,352 条、答案超 Q 的 1,638 条被排除。
- **状态文本**：阶段、双方已 Ban/Pick 英雄（由 `prefix_heroes/kind/side` 反解）、系列赛/局号。
  **不喂 selector 用的 44 维数值特征**（这是本设计的信息边界，见 §5）。
- **数据切分**：LOTO 8 赛事；本轮 test = 20260004（26 年总），train = 其余 7 赛事。
- **训练**：Qwen3-0.6B（596M）+ LoRA r=16（q/k/v/o，4.59M 可训练参数），bf16，
  梯度检查点，只在答案字母 token 上算交叉熵。3,000 条 × 2 epoch，batch 4，lr 1e-4。
- **对照臂**：同一 test fold 重训 v29np selector（ban=attn / pick=mlp，与 LOTO 完全一致），
  在同一批决策上算 Top-1/Top-3，做逐决策配对 + bootstrap CI。

## 2. 结果

### 2.1 训练诊断

- 训练集 loss：2.83 → 0.059（epoch 1）→ ≈0（epoch 2）：**完全记忆训练集**。
- 但 held-out 表现停滞甚至倒退（见 2.3），是典型的"信号不足 + 过拟合"。

### 2.2 诊断实验：同一 1500 条 test 上的各检查点（排除评估 bug）

| checkpoint | 训练量 | Top-1 | Top-3 |
|---|---|---:|---:|
| 理论随机（1/17, 3/17） | — | 0.0588 | 0.1765 |
| random-lora（未训练） | 0 | 0.0567 | 0.1653 |
| bs8-80 | 80 条 | 0.0467 | 0.1460 |
| smoke-200 | 200 条 | 0.0633 | 0.1687 |
| **3k-2ep（最充分）** | 3,000 条 × 2ep | **0.0527** | **0.1620** |

- 答案字母分布健康（各字母 40–135 次，近似均匀），不是标签偏差。
- random-lora 与理论随机吻合（0.165 vs 0.176），**评估 harness 无偏**。
- **训练越多，性能不升反略降**——最强训练检查点低于未训练随机 LoRA。

### 2.3 与 selector 的配对对照（test=20260004, n=1,500）

| phase | n | selector Top-1 | selector Top-3 | LLM Top-1 | LLM Top-3 | ΔTop-3 (LLM−sel) | 95% CI |
|---|---:|---:|---:|---:|---:|---:|---|
| ban | 772 | 0.321 | **0.544** | 0.053 | 0.176 | **−36.79pp** | [−41.3, −32.3] |
| pick | 728 | 0.262 | **0.496** | 0.052 | 0.147 | **−34.89pp** | [−39.3, −30.4] |

差距在 ban/pick 两阶段一致，CI 完全在零以下，判定稳健。

## 3. 判定

1. **NO-GO（当前设计）**：LLM 受限候选模型在 held-out 上低于随机、落后 selector ~35pp，
   不满足任何部署或继续投入的条件。
2. **属于"能力未显现"，不是"信息上限"的重复验证**：selector 在同一批决策上 Top-3 达 0.50–0.54，
   说明这批数据**有可学信号**；是 LLM 的表征/任务形式没把它学出来。这与 v31 能力特征、
   v32 相位特征那种"信号本身不存在"的关闭原因不同。
3. **结论范围严格限定**：只否定"Qwen3-0.6B + LoRA + 裸状态文本 + 单字母答案 + 小样本"
   这一具体组合。**不外推**到更大模型、更长训练、文本化强特征、CoT 推理或更大候选池。

## 4. 为什么会这样（分析，不是借口）

- **信息不对称**：selector 输入含胜率/出场率/ban 率、英雄关系、combo 等 44 维强先验；
  LLM 只看到"谁被 ban/pick 了"的裸文本。预测教练下一手高度依赖这些数值先验，
  纯状态文本在 17 选 1 上信息不足。
- **标签弱监督**：答案只有"选哪个英雄"的字母，没有"为什么"。0.6B 模型在 3k 样本上
  只能记住字母分布，无法归纳出可泛化的决策规则（loss→0 但 test 不变正是证据）。
- **任务错配**：把 listwise 排序压成 17 类单标签分类，丢掉了候选间的相对关系，
  而这恰是 selector 用 self-attention/MLP 建模的东西。

## 5. 如果未来要继续（不改动本轮结论）

按"成本从低到高、每步都是新预注册实验"排序：

1. **给 LLM 喂文本化的强特征**：把 selector 的 44 维先验（胜率/ban率/关系）转成自然语言
   一起写进 prompt，公平化信息集；这是当前结果最直接的可检验归因。
2. **更大训练规模**：全量 ~43k 条 × 2–3 epoch（4GB 卡约 8–12 小时），排除"3k 太少"。
3. **更大基座**：Qwen3-1.7B（需 ≥6GB 显存，当前 4GB 不够）或量化方案。
4. **生成式推理**：先输出简短选人理由再给字母（CoT），而非直接单字母。

任一项都需重新写预注册子协议（尤其判定规则与 selector 对照口径），不得事后追认本轮为"通过"。

## 6. 变更记录 / 复现

- 2026-11-19：搭环境（venv `.venv_llm`）、下载 Qwen3-0.6B、构造数据集、写训练/评估脚本。
  smoke（200 条）确认管线可跑、OOM 通过"trunk-only forward + 梯度检查点"解决。
- 2026-11-20：3k×2ep 训练完成；诊断脚本确认评估无偏、训练无泛化；配对对照完成。
- 对照脚本修过两个对齐 bug：`make_splits` 会重映射 di（改用 gdi 对齐）、
  `build_rows` 按 phase 过滤（te_rows 的 di 才对应 selector hits）。均在看结果前修正。

复现：
```powershell
$vp = '.venv_llm/Scripts/python.exe'
& $vp scripts/build_llm_bp_dataset.py --raw-games <prematch_games_raw.jsonl>
& $vp scripts/train_llm_bp_lora.py --test-tournament 20260004 --epochs 2 --batch-size 4 --max-train 3000 --eval-subset 1500 --out runs/llm_bp_3k
& $vp scripts/diagnose_llm_bp.py
& $vp scripts/evaluate_llm_bp.py --test-tournament 20260004 --lora runs/llm_bp_3k --eval-subset 1500
```
