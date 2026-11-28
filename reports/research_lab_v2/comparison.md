# BP Research Lab V1 — Experiment Comparison

> **DATA vs RESULTS separated.** Versions, split, ruleset and candidate pool are DATA declared in each `config.yaml`; the scores below are RESULTS under that protocol only. `—` = unrun/unavailable, never 0.

| model | top3 | delta vs A01 | coverage | status | experiment_id |
| --- | --- | --- | --- | --- | --- |
| A01 Frequency / Markov | 0.0813 | -0.0075 [-0.0666, 0.0534] | 1.0000 | ok / no_gain | BP-A-REC-001 |
| A02 LightGBM Ranking | 0.3000 | 0.2557 [0.1731, 0.3476] | 1.0000 | ok / supports_improvement | BP-A-REC-002 |
| A03 Hero Embedding + Linear | 0.1313 | 0.0508 [-0.0084, 0.1020] | 1.0000 | ok / no_gain | BP-A-REC-003 |
| A04 Two-Tower | 0.0938 | 0.0116 [-0.0420, 0.0685] | 1.0000 | ok / no_gain | BP-A-REC-004 |
| A05 Transformer | 0.0750 | 0.0018 [-0.0574, 0.0672] | 1.0000 | ok / no_gain | BP-A-REC-005 |
| A06 v29np (deployed reference) | — | — | — | unavailable / pending_reproduction | BP-A-REC-006 |

## Per-experiment detail

### BP-A-REC-001 — frequency

- Verdict: `no_gain` (status `ok`)
- Top-3: 0.08125; NLL: 10.395768767251385
- Paired delta vs uniform_legal: -0.0075396825396825415, CI [-0.0665888278388278, 0.053429487179487145], clusters 39
- Candidate coverage: 1.0
- Runtime: 55.8885s

### BP-A-REC-002 — lightgbm

- Verdict: `supports_improvement` (status `ok`)
- Top-3: 0.3; NLL: 3.5605740451604277
- Paired delta vs A01_frequency: 0.2556878306878307, CI [0.17313390313390314, 0.34757402319902314], clusters 39
- Candidate coverage: 1.0
- Runtime: 11.9133s

### BP-A-REC-003 — hero_embedding_linear

- Verdict: `no_gain` (status `ok`)
- Top-3: 0.13125; NLL: 4.747782889920645
- Paired delta vs A01_frequency: 0.05077330077330077, CI [-0.00836487586487585, 0.10201414326414324], clusters 39
- Candidate coverage: 1.0
- Runtime: 13.4666s

### BP-A-REC-004 — two_tower

- Verdict: `no_gain` (status `ok`)
- Top-3: 0.09375; NLL: 4.751279920212655
- Paired delta vs A01_frequency: 0.0115995115995116, CI [-0.04199786324786323, 0.06846153846153845], clusters 39
- Candidate coverage: 1.0
- Runtime: 13.934s

### BP-A-REC-005 — transformer

- Verdict: `no_gain` (status `ok`)
- Top-3: 0.075; NLL: 4.918687787131815
- Paired delta vs A01_frequency: 0.0017704517704517698, CI [-0.05743742368742368, 0.06715506715506715], clusters 39
- Candidate coverage: 1.0
- Runtime: 15.7418s

### BP-A-REC-006 — v29np

- Verdict: `pending_reproduction` (status `unavailable`)
- Top-3: —; NLL: —
- Paired delta vs A01_frequency: —, CI —, clusters —
- Candidate coverage: —
- Runtime: 12.4352s

