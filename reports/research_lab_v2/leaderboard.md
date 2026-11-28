# BP Research Lab V1 — Leaderboard

> **DATA vs RESULTS separated.** DATA = dataset/split/ruleset/candidate-pool declared in each archived `config.yaml`; RESULTS = the paired metrics below. Numbers are comparable only inside one protocol. `—` means unrun or unavailable; it is never 0.

| model | top3 | delta vs A01 | coverage | status | experiment_id |
| --- | --- | --- | --- | --- | --- |
| A01 Frequency / Markov | 0.0813 | -0.0075 [-0.0666, 0.0534] | 1.0000 | ok / no_gain | BP-A-REC-001 |
| A02 LightGBM Ranking | 0.3000 | 0.2557 [0.1731, 0.3476] | 1.0000 | ok / supports_improvement | BP-A-REC-002 |
| A03 Hero Embedding + Linear | 0.1313 | 0.0508 [-0.0084, 0.1020] | 1.0000 | ok / no_gain | BP-A-REC-003 |
| A04 Two-Tower | 0.0938 | 0.0116 [-0.0420, 0.0685] | 1.0000 | ok / no_gain | BP-A-REC-004 |
| A05 Transformer | 0.0750 | 0.0018 [-0.0574, 0.0672] | 1.0000 | ok / no_gain | BP-A-REC-005 |
| A06 v29np (deployed reference) | — | — | — | unavailable / pending_reproduction | BP-A-REC-006 |

## Data manifest (from archived configs)

| experiment_id | dataset | split | ruleset | validity | candidate pool | synthetic |
| --- | --- | --- | --- | --- | --- | --- |
| BP-A-REC-001 | bp_dataset_v1 | forward_v1 | kpl_global_bp | rework_tier_b | full_legal_pool | False |
| BP-A-REC-002 | bp_dataset_v1 | forward_v1 | kpl_global_bp | rework_tier_b | full_legal_pool | False |
| BP-A-REC-003 | bp_dataset_v1 | forward_v1 | kpl_global_bp | rework_tier_b | full_legal_pool | False |
| BP-A-REC-004 | bp_dataset_v1 | forward_v1 | kpl_global_bp | rework_tier_b | full_legal_pool | False |
| BP-A-REC-005 | bp_dataset_v1 | forward_v1 | kpl_global_bp | rework_tier_b | full_legal_pool | False |
| BP-A-REC-006 | bp_dataset_v1 | forward_v1 | kpl_global_bp | rework_tier_b | full_legal_pool | False |
