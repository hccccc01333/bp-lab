# Experiment BP-RW-REC-006 — frequency

- **Verdict:** `supports_improvement`
- **Status:** `ok`
- **Primary metric:** top3
- **Baseline:** A01_frequency (source: archived A01 predictions (reports\research_lab_v2\BP-A-REC-001\predictions.parquet))
- **Paired delta:** 0.06886446886446886 CI [+0.0108, +0.1504], clusters=39
- **Sign test:** {'positive': 6, 'negative': 1, 'ties': 32, 'p': 0.125, 'alternative': 'two-sided'}

## DATA vs RESULTS separated

- DATA: dataset `bp_dataset_v1`, split `forward_v1`, ruleset `kpl_global_bp`, validity `rework_global`, candidate pool `full_legal_pool`, synthetic=False, cutoff `2026-10-27`.
- PROTOCOL: origin `FINAL`, seed `42`, seeds_planned `[42]`, max_train_tasks `4000`, blind_test `False`, eval corpus `—`.
- CORPUS: `data\processed\hero_reworks\games_global.parquet`, games dropped by validity filter: 7982, meta rates `lagged`, version audit stale slots 133.
- CORPUS PROVENANCE: {'train_val': 'D:\\Projects\\KPLBPagentRL\\data\\processed\\hero_reworks\\games_global.parquet'}.
- RESULTS: top3 `0.13125`, NLL `5.046238612818724`, coverage `1.0`. Absolute values are only comparable inside this protocol.

## Caveats

- validity='rework_global' is not a default game-level policy; corpus provenance must be recorded explicitly (sensitivity / non-default corpus)
- meta_rate_mode=lagged: per-decision as-of rates, no full-corpus meta leak
- audit_leakage deferred: no tasks supplied to preflight
- meta_rate_mode=lagged: per-decision as-of pick/ban rates replace heroes.parquet full-corpus rates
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
