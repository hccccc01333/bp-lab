# Experiment BP-A-REC-001 — frequency

- **Verdict:** `supports_improvement`
- **Status:** `ok`
- **Primary metric:** top3
- **Baseline:** uniform_legal (source: uniform_legal (constructed in runner))
- **Paired delta:** 0.23345528455284553 CI [+0.2132, +0.2510], clusters=41
- **Sign test:** {'positive': 41, 'negative': 0, 'ties': 0, 'p': 9.094947017729282e-13, 'alternative': 'two-sided'}

## DATA vs RESULTS separated

- DATA: dataset `bp_dataset_v1`, split `forward_v1`, ruleset `kpl_global_bp`, validity `rework_tier_b`, candidate pool `full_legal_pool`, synthetic=False, cutoff `2026-10-27`.
- PROTOCOL: origin `FINAL`, seed `49`, seeds_planned `[45, 46, 47, 48, 49]`, max_train_tasks `50000`, blind_test `False`, eval corpus `—`.
- CORPUS: `data\processed\hero_reworks\games_valid_tier_b.parquet`, games dropped by validity filter: 7407, meta rates `asof_full`, version audit stale slots 36608.
- CORPUS PROVENANCE: {'train_val': 'D:\\Projects\\KPLBPagentRL\\data\\processed\\hero_reworks\\games_valid_tier_b.parquet'}.
- RESULTS: top3 `0.29393939393939394`, NLL `3.9239908233955294`, coverage `1.0`. Absolute values are only comparable inside this protocol.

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
- unfiltered sensitivity: meta_rate_mode=asof_full: per-decision as-of pick/ban rates replace heroes.parquet full-corpus rates; role annotations are static (undated hero_role_patch.json is not applied to heroes.parquet, so no dated role leak was introduced)
- unfiltered sensitivity: validity=unfiltered: stale_game_rate=0.751, n_games_dropped=0
- unfiltered sensitivity: [train] 2020100101 g1: incomplete ban list
- unfiltered sensitivity: [train] 2020110601 g3: incomplete ban list
- unfiltered sensitivity: [train] 20210020104302 g1: incomplete ban list
- unfiltered sensitivity: [train] 2021073003 g3: incomplete ban list
- unfiltered sensitivity: [train] 2021080703 g1: incomplete ban list
- unfiltered sensitivity: [train] 2021081201 g1: incomplete ban list
- unfiltered sensitivity: [train] 2021092301 g1: incomplete ban list
- unfiltered sensitivity: [train] 2021100101 g2: incomplete ban list
- unfiltered sensitivity: [train] 2021102801 g2: incomplete ban list
- unfiltered sensitivity: [train] 2021110701 g1: incomplete ban list
- unfiltered sensitivity: [train] 2021110702 g1: incomplete ban list
- unfiltered sensitivity: [train] 2021112101 g3: incomplete ban list
- unfiltered sensitivity: [train] 2022020901 g1: incomplete ban list
- unfiltered sensitivity: [train] 2022021202 g2: incomplete ban list
- unfiltered sensitivity: [train] 2022022402 g1: incomplete ban list
- unfiltered sensitivity: [train] 2022022701 g3: incomplete ban list
- unfiltered sensitivity: [train] 2022030302 g1: incomplete ban list
- unfiltered sensitivity: [train] 2022041702 g1: incomplete ban list
- unfiltered sensitivity: [train] 2023031001 g3: incomplete ban list
- unfiltered sensitivity: [train] 2023042101 g1: incomplete ban list
- unfiltered sensitivity: [train] 2023050701 g4: incomplete ban list
- unfiltered sensitivity: [train] 2023072701 g2: incomplete ban list
- unfiltered sensitivity: [train] 2023073001 g2: incomplete ban list
- unfiltered sensitivity: [train] 2023101602 g1: incomplete ban list
- unfiltered sensitivity: [train] 2024081103 g2: incomplete ban list
- unfiltered sensitivity: [train] 2024082201 g3: incomplete ban list
- unfiltered sensitivity: [train] 2025040603 g2: incomplete ban list
- unfiltered sensitivity: [train] 2025071902 g2: incomplete ban list
- unfiltered sensitivity: [train] 2025101201 g4: incomplete ban list
- unfiltered sensitivity: [train] 2026042503 g3: incomplete ban list
- unfiltered sensitivity: [train] 2026042601 g4: incomplete ban list
- unfiltered sensitivity: [train] 2026062701 g4: incomplete ban list
- unfiltered sensitivity: [train] 2026071003 g4: incomplete ban list
- unfiltered sensitivity: [train] 2026073001 g5: incomplete ban list
- unfiltered sensitivity: [train] 2026081401 g5: incomplete ban list
- unfiltered sensitivity: [train] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- unfiltered sensitivity: [val] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- unfiltered sensitivity: [test] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.

## Data-validity sensitivity (A01 only)

- cleaned `rework_tier_b` top3: 0.29393939393939394
- unfiltered top3: 0.09333333333333334 (delta -0.2006)
- Same A01 algorithm and hyperparams, same held-out 2026-10 decisions; only the TRAINING corpus differs (rework_tier_b vs unfiltered). A non-zero delta is a data-validity effect from stale-hero training decisions, not an algorithm effect. The cleaned number is the V1 headline; unfiltered is sensitivity only.
