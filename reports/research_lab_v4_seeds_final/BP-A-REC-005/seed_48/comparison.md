# Experiment BP-A-REC-005 — transformer

- **Verdict:** `supports_improvement`
- **Status:** `ok`
- **Primary metric:** top3
- **Baseline:** A01_frequency (source: archived A01 predictions (reports\research_lab_v4_seeds_final\BP-A-REC-001\seed_48\predictions.parquet))
- **Paired delta:** 0.16184959349593495 CI [+0.1448, +0.1773], clusters=41
- **Sign test:** {'positive': 41, 'negative': 0, 'ties': 0, 'p': 9.094947017729282e-13, 'alternative': 'two-sided'}

## DATA vs RESULTS separated

- DATA: dataset `bp_dataset_v1`, split `forward_v1`, ruleset `kpl_global_bp`, validity `rework_tier_b`, candidate pool `full_legal_pool`, synthetic=False, cutoff `2026-10-27`.
- PROTOCOL: origin `FINAL`, seed `48`, seeds_planned `[45, 46, 47, 48, 49]`, max_train_tasks `50000`, blind_test `False`, eval corpus `—`.
- CORPUS: `data\processed\hero_reworks\games_valid_tier_b.parquet`, games dropped by validity filter: 7407, meta rates `asof_full`, version audit stale slots 36608.
- CORPUS PROVENANCE: {'train_val': 'D:\\Projects\\KPLBPagentRL\\data\\processed\\hero_reworks\\games_valid_tier_b.parquet'}.
- RESULTS: top3 `0.45636363636363636`, NLL `2.9502342696175656`, coverage `1.0`. Absolute values are only comparable inside this protocol.

## Caveats

- meta_rate_mode=asof_full: per-decision as-of rates, no full-corpus meta leak
- audit_leakage deferred: no tasks supplied to preflight
- meta_rate_mode=asof_full: per-decision as-of pick/ban rates replace heroes.parquet full-corpus rates; role annotations are static (undated hero_role_patch.json is not applied to heroes.parquet, so no dated role leak was introduced)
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
- [val] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- [test] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
