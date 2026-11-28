# Experiment BP-RW-REC-005 — frequency

- **Verdict:** `supports_improvement`
- **Status:** `ok`
- **Primary metric:** top3
- **Baseline:** A01_frequency (source: archived A01 predictions (reports\research_lab\BP-A-REC-001\predictions.parquet))
- **Paired delta:** 0.12327024827024828 CI [+0.0277, +0.2262], clusters=39
- **Sign test:** {'positive': 15, 'negative': 4, 'ties': 20, 'p': 0.0192108154296875, 'alternative': 'two-sided'}

## DATA vs RESULTS separated

- DATA: dataset `bp_dataset_v1`, split `forward_v1`, ruleset `kpl_global_bp`, validity `rework_hero_soft_b`, candidate pool `full_legal_pool`, synthetic=False, cutoff `2026-10-27`.
- PROTOCOL: origin `FINAL`, seed `42`, seeds_planned `[42]`, max_train_tasks `4000`, blind_test `False`, eval corpus `—`.
- CORPUS: `data\processed\games.parquet`, games dropped by validity filter: 0, meta rates `full_corpus`, version audit stale slots 218.
- CORPUS PROVENANCE: {'train_val': 'D:\\Projects\\KPLBPagentRL\\data\\processed\\games.parquet'}.
- RESULTS: top3 `0.19375`, NLL `4.954730793658071`, coverage `1.0`. Absolute values are only comparable inside this protocol.

## Caveats

- validity='rework_hero_soft_b' requires per-decision adjustments; the rework-aware runner must materialise them from the variant sidecars and pass them to fit
- audit_leakage deferred: no tasks supplied to preflight
- meta_rate_asof_leak: heroes.parquet pick/ban rates span the whole corpus; experiments using them as as-of features need a lagged table (TODO: V2) or must be labelled leaked (documented V1 limitation)
- validity=rework_hero_soft_b: stale_game_rate=0.751, n_games_dropped=0
- [train] 2020100101 g1: incomplete ban list
- [train] 2020110601 g3: incomplete ban list
- [train] 20210020104302 g1: incomplete ban list
- [train] 2021073003 g3: incomplete ban list
- [train] 2021080703 g1: incomplete ban list
- [train] 2021081201 g1: incomplete ban list
- [train] 2021092301 g1: incomplete ban list
- [train] 2021100101 g2: incomplete ban list
- [train] 2021102801 g2: incomplete ban list
- [train] 2021110701 g1: incomplete ban list
- [train] 2021110702 g1: incomplete ban list
- [train] 2021112101 g3: incomplete ban list
- [train] 2022020901 g1: incomplete ban list
- [train] 2022021202 g2: incomplete ban list
- [train] 2022022402 g1: incomplete ban list
- [train] 2022022701 g3: incomplete ban list
- [train] 2022030302 g1: incomplete ban list
- [train] 2022041702 g1: incomplete ban list
- [train] 2023031001 g3: incomplete ban list
- [train] 2023042101 g1: incomplete ban list
- [train] 2023050701 g4: incomplete ban list
- [train] 2023072701 g2: incomplete ban list
- [train] 2023073001 g2: incomplete ban list
- [train] 2023101602 g1: incomplete ban list
- [train] 2024081103 g2: incomplete ban list
- [train] 2024082201 g3: incomplete ban list
- [train] 2025040603 g2: incomplete ban list
- [train] 2025071902 g2: incomplete ban list
- [train] 2025101201 g4: incomplete ban list
- [train] 2026042503 g3: incomplete ban list
- [train] 2026042601 g4: incomplete ban list
- [train] 2026062701 g4: incomplete ban list
- [train] 2026071003 g4: incomplete ban list
- [train] 2026073001 g5: incomplete ban list
- [train] 2026081401 g5: incomplete ban list
- [train] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- [train] sampled 160/178530 decisions with seed=42
- [val] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- [val] sampled 160/780 decisions with seed=42
- [test] blind_game7=True but the offline corpus has no usable 3-3 game-7 records (only 2 game_no=7 rows, none blind); use --synthetic --blind-game7 to exercise the BlindPickState path.
- [test] sampled 160/3300 decisions with seed=42
- [train] per-decision adjustments materialised: validity=rework_hero_soft_b: adjustment=both materialised from base sidecars via stamped battle_id; the rework-aware runner passes it to fit() explicitly ({'n_tasks': 160, 'n_game_groups': 160, 'n_unique_key': 160, 'n_disambiguated_by_hero_overlap': 0, 'adjustment': 'both', 'family': 'base', 'n_masked_decisions': 159, 'n_mask_slots': 2625, 'weight_min': 0.7941176470588236, 'weight_max': 1.0, 'weight_mean': 0.9283088235294119}); the caller must pass these to fit()
- [val] per-decision adjustments materialised: validity=rework_hero_soft_b: adjustment=both materialised from base sidecars via stamped battle_id; the rework-aware runner passes it to fit() explicitly ({'n_tasks': 160, 'n_game_groups': 39, 'n_unique_key': 39, 'n_disambiguated_by_hero_overlap': 0, 'adjustment': 'both', 'family': 'base', 'n_masked_decisions': 159, 'n_mask_slots': 3130, 'weight_min': 1.0, 'weight_max': 1.0, 'weight_mean': 1.0}); the caller must pass these to fit()
- [test] per-decision adjustments materialised: validity=rework_hero_soft_b: adjustment=both materialised from base sidecars via stamped battle_id; the rework-aware runner passes it to fit() explicitly ({'n_tasks': 160, 'n_game_groups': 98, 'n_unique_key': 98, 'n_disambiguated_by_hero_overlap': 0, 'adjustment': 'both', 'family': 'base', 'n_masked_decisions': 157, 'n_mask_slots': 2561, 'weight_min': 1.0, 'weight_max': 1.0, 'weight_mean': 1.0}); the caller must pass these to fit()
- validity=rework_hero_soft_b: adjustment=both materialised from base sidecars via stamped battle_id; the rework-aware runner passes it to fit() explicitly
- meta_rate_asof_leak declared; positive claims carry a caveat

**Verdict caveat:** Validity audit declares meta_rate_asof_leak=True: heroes.parquet pick/ban rates span the whole corpus. Any positive result is at most supports_improvement, never a verified win.
