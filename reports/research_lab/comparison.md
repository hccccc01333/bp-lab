# BP Research Lab V1 — Experiment Comparison

> **DATA vs RESULTS separated.** Versions, split, ruleset and candidate pool are DATA declared in each `config.yaml`; the scores below are RESULTS under that protocol only. `—` = unrun/unavailable, never 0.

| model | top3 | delta vs A01 | coverage | status | experiment_id |
| --- | --- | --- | --- | --- | --- |
| A01 Frequency / Markov | 0.1250 | 0.0382 [-0.0207, 0.1026] | 1.0000 | ok / no_gain | BP-A-REC-001 |
| A02 LightGBM Ranking | 0.2437 | 0.1300 [0.0506, 0.2257] | 1.0000 | ok / supports_improvement | BP-A-REC-002 |
| A03 Hero Embedding + Linear | 0.1313 | 0.0050 [-0.0499, 0.0538] | 1.0000 | ok / no_gain | BP-A-REC-003 |
| A04 Two-Tower | 0.0938 | -0.0341 [-0.0955, 0.0278] | 1.0000 | ok / no_gain | BP-A-REC-004 |
| A05 Transformer | 0.0750 | -0.0440 [-0.1144, 0.0390] | 1.0000 | ok / no_gain | BP-A-REC-005 |
| A06 v29np (deployed reference) | — | — | — | unavailable / pending_reproduction | BP-A-REC-006 |

## Per-experiment detail

### BP-A-REC-001 — frequency

- Verdict: `no_gain` (status `ok`)
- Top-3: 0.125; NLL: 5.085654489174182
- Paired delta vs uniform_legal: 0.03818681318681319, CI [-0.020699786324786314, 0.10261217948717949], clusters 39
- Candidate coverage: 1.0
- Runtime: 110.4077s

### BP-A-REC-002 — lightgbm

- Verdict: `supports_improvement` (status `ok`)
- Top-3: 0.24375; NLL: 3.9833597831420704
- Paired delta vs A01_frequency: 0.13001628001628, CI [0.05064662189662193, 0.22571988196988194], clusters 39
- Candidate coverage: 1.0
- Runtime: 19.9034s

### BP-A-REC-003 — hero_embedding_linear

- Verdict: `no_gain` (status `ok`)
- Top-3: 0.13125; NLL: 4.747782889920645
- Paired delta vs A01_frequency: 0.005046805046805045, CI [-0.04987535612535612, 0.05379527879527875], clusters 39
- Candidate coverage: 1.0
- Runtime: 18.6731s

### BP-A-REC-004 — two_tower

- Verdict: `no_gain` (status `ok`)
- Top-3: 0.09375; NLL: 4.750900331615097
- Paired delta vs A01_frequency: -0.03412698412698413, CI [-0.09547161172161173, 0.027846459096459004], clusters 39
- Candidate coverage: 1.0
- Runtime: 19.0938s

### BP-A-REC-005 — transformer

- Verdict: `no_gain` (status `ok`)
- Top-3: 0.075; NLL: 4.918687787131815
- Paired delta vs A01_frequency: -0.04395604395604395, CI [-0.11438186813186814, 0.03901098901098901], clusters 39
- Candidate coverage: 1.0
- Runtime: 22.5456s

### BP-A-REC-006 — v29np

- Verdict: `pending_reproduction` (status `unavailable`)
- Top-3: —; NLL: —
- Paired delta vs A01_frequency: —, CI —, clusters —
- Candidate coverage: —
- Runtime: 18.031s

