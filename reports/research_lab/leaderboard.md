# BP Research Lab V1 — Leaderboard

> **DATA vs RESULTS separated.** DATA = dataset/split/ruleset/candidate-pool declared in each archived `config.yaml`; RESULTS = the paired metrics below. Numbers are comparable only inside one protocol. `—` means unrun or unavailable; it is never 0.

| model | top3 | delta vs A01 | coverage | status | experiment_id |
| --- | --- | --- | --- | --- | --- |
| A01 Frequency / Markov | 0.1250 | 0.0382 [-0.0207, 0.1026] | 1.0000 | ok / no_gain | BP-A-REC-001 |
| A02 LightGBM Ranking | 0.2437 | 0.1300 [0.0506, 0.2257] | 1.0000 | ok / supports_improvement | BP-A-REC-002 |
| A03 Hero Embedding + Linear | 0.1313 | 0.0050 [-0.0499, 0.0538] | 1.0000 | ok / no_gain | BP-A-REC-003 |
| A04 Two-Tower | 0.0938 | -0.0341 [-0.0955, 0.0278] | 1.0000 | ok / no_gain | BP-A-REC-004 |
| A05 Transformer | 0.0750 | -0.0440 [-0.1144, 0.0390] | 1.0000 | ok / no_gain | BP-A-REC-005 |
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
