# Experiment BP-A-REC-002 — lightgbm

- **Verdict:** `supports_improvement`
- **Status:** `ok`
- **Primary metric:** top3
- **Baseline:** A01_frequency (source: archived A01 predictions (reports\research_lab\BP-A-REC-001\predictions.parquet))
- **Paired delta:** 0.13001628001628 CI [+0.0506, +0.2257], clusters=39
- **Sign test:** {'positive': 15, 'negative': 3, 'ties': 21, 'p': 0.007537841796875, 'alternative': 'two-sided'}

## DATA vs RESULTS separated

- DATA: dataset `bp_dataset_v1`, split `forward_v1`, ruleset `kpl_global_bp`, validity `rework_tier_b`, candidate pool `full_legal_pool`, synthetic=False, cutoff `2026-10-27`.
- CORPUS: `data\processed\hero_reworks\games_valid_tier_b.parquet`, games dropped by validity filter: 7407.
- RESULTS: top3 `0.24375`, NLL `3.9833597831420704`, coverage `1.0`. Absolute values are only comparable inside this protocol.

## Caveats

- audit_leakage deferred: no tasks supplied to preflight
- meta_rate_asof_leak: heroes.parquet pick/ban rates span the whole corpus; experiments using them as as-of features need a lagged table (TODO: V2) or must be labelled leaked (documented V1 limitation)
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
- meta_rate_asof_leak declared; positive claims carry a caveat

**Verdict caveat:** Validity audit declares meta_rate_asof_leak=True: heroes.parquet pick/ban rates span the whole corpus. Any positive result is at most supports_improvement, never a verified win; verification needs a lagged meta-rate table.
