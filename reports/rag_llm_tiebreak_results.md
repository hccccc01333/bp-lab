# RAG+LLM tie-break 结果（pick 主判定）

- 协议：`docs/prereg_rag_llm_tiebreak.md`
- 高熵层：n=110（margin 最小 25%），8 个大场
- 打分口径：部署 serve 路径（与盲测 OOS 同法，Top-3≈35%）

| 臂 | 与教练动作 Top-1 一致率 |
|---|---:|
| S0 selector Top-1 | 0.0727 |
| S1 RAG+LLM 语义 tie-break | 0.0636 |
| S2 随机二选一安慰剂 | 0.0727 |

- Δ1 = S1−S0 = -0.0001 CI95 [-0.0270, +0.0000]
- Δ2 = S1−S2 = -0.0001 CI95 [-0.0804, +0.0612]
- **判定：NO_POSITIVE**

> 一致率≠胜率。NO_POSITIVE 即按预注册关闭该检验线，不进入部署。