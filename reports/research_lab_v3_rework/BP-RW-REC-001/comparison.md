# Experiment BP-RW-REC-001 — frequency

- **Verdict:** `no_gain`
- **Status:** `ok`
- **Primary metric:** top3
- **Baseline:** A01_frequency (source: archived A01 predictions (reports\research_lab_v2\BP-A-REC-001\predictions.parquet))
- **Paired delta:** 0.0 CI [+0.0000, +0.0000], clusters=39
- **Sign test:** {'positive': 0, 'negative': 0, 'ties': 39, 'p': nan, 'alternative': 'two-sided'}

## DATA vs RESULTS separated

- DATA: dataset `bp_dataset_v1`, split `forward_v1`, ruleset `kpl_global_bp`, validity `rework_tier_b`, candidate pool `full_legal_pool`, synthetic=False, cutoff `2026-10-27`.
- PROTOCOL: origin `FINAL`, seed `42`, seeds_planned `[42]`, max_train_tasks `4000`, blind_test `False`, eval corpus `—`.
- CORPUS: `data\processed\hero_reworks\games_valid_tier_b.parquet`, games dropped by validity filter: 7407, meta rates `lagged`, version audit stale slots 131.
- CORPUS PROVENANCE: {'train_val': 'D:\\Projects\\KPLBPagentRL\\data\\processed\\hero_reworks\\games_valid_tier_b.parquet'}.
- RESULTS: top3 `0.08125`, NLL `10.395768767251385`, coverage `1.0`. Absolute values are only comparable inside this protocol.

## Caveats

- meta_rate_mode=lagged: per-decision as-of rates, no full-corpus meta leak
- audit_leakage deferred: no tasks supplied to preflight
- meta_rate_mode=lagged: per-decision as-of pick/ban rates replace heroes.parquet full-corpus rates
- validity=rework_tier_b: stale_game_rate=0.000, n_games_dropped=7407
- [train] 2023042101 g1: incomplete ban list
- [train] 2025071902 g2: incomplete ban list
- [train] 2026042503 g3: incomplete ban list
- [train] 2026042601 g4: incomplete ban list
- [train] 2026062701 g4: incomplete ban list
- [train] 2026071003 g4: incomplete ban list
- [train] 2026073001 g5: incomplete ban list
- [train] 2026081401 g5: incomplete ban list
- [train] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- [train] sampled 160/44188 decisions with seed=42
- [val] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- [val] sampled 160/780 decisions with seed=42
- [test] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- [test] sampled 160/3300 decisions with seed=42
