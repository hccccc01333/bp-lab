# Experiment BP-RW-REC-006 — frequency

- **Verdict:** `supports_improvement`
- **Status:** `ok`
- **Primary metric:** top3
- **Baseline:** A01_frequency (source: archived A01 predictions (reports\research_lab\BP-A-REC-001\predictions.parquet))
- **Paired delta:** 0.10757020757020758 CI [+0.0407, +0.1940], clusters=39
- **Sign test:** {'positive': 12, 'negative': 3, 'ties': 24, 'p': 0.03515625, 'alternative': 'two-sided'}

## DATA vs RESULTS separated

- DATA: dataset `bp_dataset_v1`, split `forward_v1`, ruleset `kpl_global_bp`, validity `rework_global`, candidate pool `full_legal_pool`, synthetic=False, cutoff `2026-10-27`.
- PROTOCOL: origin `FINAL`, seed `42`, seeds_planned `[42]`, max_train_tasks `4000`, blind_test `False`, eval corpus `—`.
- CORPUS: `data\processed\hero_reworks\games_global.parquet`, games dropped by validity filter: 7982, meta rates `full_corpus`, version audit stale slots 133.
- CORPUS PROVENANCE: {'train_val': 'D:\\Projects\\KPLBPagentRL\\data\\processed\\hero_reworks\\games_global.parquet'}.
- RESULTS: top3 `0.20625`, NLL `4.795685811837028`, coverage `1.0`. Absolute values are only comparable inside this protocol.

## Caveats

- validity='rework_global' is not a default game-level policy; corpus provenance must be recorded explicitly (sensitivity / non-default corpus)
- audit_leakage deferred: no tasks supplied to preflight
- meta_rate_asof_leak: heroes.parquet pick/ban rates span the whole corpus; experiments using them as as-of features need a lagged table (TODO: V2) or must be labelled leaked (documented V1 limitation)
- validity=rework_global: stale_game_rate=0.009, n_games_dropped=7982
- [train] 2025101201 g4: incomplete ban list
- [train] 2026042503 g3: incomplete ban list
- [train] 2026042601 g4: incomplete ban list
- [train] 2026062701 g4: incomplete ban list
- [train] 2026071003 g4: incomplete ban list
- [train] 2026073001 g5: incomplete ban list
- [train] 2026081401 g5: incomplete ban list
- [train] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- [train] sampled 160/32776 decisions with seed=42
- [val] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- [val] sampled 160/780 decisions with seed=42
- [test] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- [test] sampled 160/3300 decisions with seed=42
- meta_rate_asof_leak declared; positive claims carry a caveat

**Verdict caveat:** Validity audit declares meta_rate_asof_leak=True: heroes.parquet pick/ban rates span the whole corpus. Any positive result is at most supports_improvement, never a verified win.
