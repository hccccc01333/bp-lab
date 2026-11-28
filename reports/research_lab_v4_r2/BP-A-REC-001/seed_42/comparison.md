# Experiment BP-A-REC-001 — frequency

- **Verdict:** `supports_improvement`
- **Status:** `ok`
- **Primary metric:** top3
- **Baseline:** uniform_legal (source: uniform_legal (constructed in runner))
- **Paired delta:** 0.20964422142483372 CI [+0.1944, +0.2241], clusters=70
- **Sign test:** {'positive': 70, 'negative': 0, 'ties': 0, 'p': 1.6940658945086007e-21, 'alternative': 'two-sided'}

## DATA vs RESULTS separated

- DATA: dataset `bp_dataset_v1`, split `forward_v1`, ruleset `kpl_global_bp`, validity `rework_tier_b`, candidate pool `full_legal_pool`, synthetic=False, cutoff `2026-10-27`.
- PROTOCOL: origin `R2`, seed `42`, seeds_planned `[42, 43, 44]`, max_train_tasks `50000`, blind_test `False`, eval corpus `—`.
- CORPUS: `data\processed\hero_reworks\games_valid_tier_b.parquet`, games dropped by validity filter: 7407, meta rates `asof_full`, version audit stale slots 36011.
- CORPUS PROVENANCE: {'train_val': 'D:\\Projects\\KPLBPagentRL\\data\\processed\\hero_reworks\\games_valid_tier_b.parquet'}.
- RESULTS: top3 `0.2622427253371185`, NLL `3.8786482327673246`, coverage `1.0`. Absolute values are only comparable inside this protocol.

## Caveats

- meta_rate_mode=asof_full: per-decision as-of rates, no full-corpus meta leak
- custom split_windows: leakage audit uses the override windows
- audit_leakage deferred: no tasks supplied to preflight
- meta_rate_mode=asof_full: per-decision as-of pick/ban rates replace heroes.parquet full-corpus rates; role annotations are static (undated hero_role_patch.json is not applied to heroes.parquet, so no dated role leak was introduced)
- validity=rework_tier_b: stale_game_rate=0.000, n_games_dropped=7407
- [train] 2023042101 g1: incomplete ban list
- [train] 2025071902 g2: incomplete ban list
- [train] 2026042503 g3: incomplete ban list
- [train] 2026042601 g4: incomplete ban list
- [train] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- [val] 2026062701 g4: incomplete ban list
- [val] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- [test] 2026071003 g4: incomplete ban list
- [test] 2026073001 g5: incomplete ban list
- [test] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- data-validity sensitivity skipped: dual-corpus or rolling origin: the same clean 2026-10 test tasks that the A01 unfiltered refit assumes do not hold

## Data-validity sensitivity (A01 only)

- cleaned `None` top3: —
- unfiltered top3: — (delta —)
- 
