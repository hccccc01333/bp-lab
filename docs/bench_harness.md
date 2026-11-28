# Unified BP benchmark harness (usage)

All writes go to `reports/bench/`. The harness is read-only with respect to
the rest of the project. CPU only; no GPU/training is performed.

## Run

```powershell
python -I scripts/bench_smoke.py --sample 200 --seeds 42
python -I scripts/bench_smoke.py --sample 200 --seeds 42 43
python -I scripts/bench_smoke.py --synthetic --sample 60 --seeds 42 --blind-game7
```

Useful flags: `--split {train,val,test,forward}`, `--bo {0,3,5,7}`,
`--ban-count {0,4,5}`, `--no-global-bp`, `--info-mode`, `--horizon`,
`--algorithms NAME [NAME ...]`, `--n-boot`, `--baseline`, `--out-dir`.

## Outputs (unique timestamped names; existing reports are never overwritten)

- `reports/bench/bench_<stamp>_<id>.json` — manifest (protocol version, data
  cutoff, seeds, split windows, 2-day snapshot-lag policy, algorithm metadata,
  explicit negative-result fields), overall/stratified metrics, multi-seed
  summary, paired cluster-bootstrap comparisons.
- `..._per_decision.csv` — one row per (decision, algorithm) with Top-1/3/5,
  NLL, Brier, ECE inputs, entropy, illegal-mask violations, latency.
- `..._summary.csv` — same metrics aggregated overall and by phase, game
  index, BO, hand index, side.

## Registered algorithms

**P0 (7)**: `uniform_legal`, `meta_prior`, `meta_prior_lagged_91m`, `recent_window_prior`,
`coach_imitation_surrogate`, `ilp_lineup`, `series_dp_marginal`.

**P1 batch 1 (10)**: `listnet_hero_id`, `masked_bc`, `behavior_transformer`,
`rm_plus_reduced`, `cfr_plus_reduced`, `dcfr_reduced`, `qre_logit`,
`pimc_determinization`, `gumbel_mcts_lite`, `one_step_rosmo`.

**P2 (5)**: `discrete_iql`, `discrete_cql`, `td3_bc_discrete`,
`masked_ppo`, `masked_ppo_bc_warm`.

**P3 (9)**: `cpsat_lineup`, `bwk_primal_dual`, `lazy_submodular_greedy`,
`dron_opponent_embed`, `psro_lite_br`, `series_dp_full`, `blind_g7_batch`,
`team_conditional_prior`, `team_conditional_recent`. Total registered: **31**.

Condition flags: `--recent-window-days` (S4), `--no-global-bp` (S2),
`--train-fraction` (S5), `--info-mode` (S3), `--bo` (S1), `--horizon`,
`--listnet-temperature` (S6, diagnostic only).

Forward OOS flags: `--games-path data/processed/games_with_nov.parquet`
(44 real chronological 2026-11 games from the win-rate project, converted by
`scripts/build_november_games.py`), `--as-of-date 2026-11-01`,
`--train-cutoff 2026-09-01`. See `docs/prereg_forward_nov.md`.
`--league-id` restricts the corpus to one competition (S8 cross-league robustness).

Total registered after BTL: **37** (adds `seq_opponent_gru`,
`game_index_prior`, `opp_adapt_prior`, `btl_hero_strength`,
`btl_lineup`, `btl_one_step`).

Label audit corpus: `data/processed/games_with_nov_reconstructed.parquet`
(sorted-set reconstruction twin for S11); built by `scripts/s11_prepare.py`.

P1 modules register on import; `runner.py` imports them explicitly. They are all
labelled as research surrogates / mechanism tests in the manifest's
`negative_results.proxies_explicitly_labelled` — none is the deployed selector
and none may be used for win-rate claims. Details:
`docs/bench_p1_imitation.md`, `docs/bench_p1_gametheory.md`, `docs/bench_p1_search.md`,
`docs/bench_p2_offline_rl.md`, `docs/bench_p2_policy_rl.md`.

Results index: [`docs/algorithm_panorama_report.md`](algorithm_panorama_report.md).

Add another scorer with `@register("name", description=..., surrogate=False,
reused_asset=..., caveats=...)` in `src/kplbp/bench/algorithms.py`; the
runner discovers it automatically.

## Caveats

- `coach_imitation_surrogate` is a transparent conditional-frequency stand-in,
  **NOT the deployed selector** (`SelectorAssist`/v12/v9 checkpoints were not
  wired: too many frozen auxiliary assets and documented offline/serve skew).
- `series_dp_marginal` reuses the exact series DP, but its per-game win
  probability is a proxy, not a trained value model.
- `ilp_lineup` uses descriptive meta coefficients and a P0 ILP with a node
  budget; synthetic hero tables fall back to a labelled greedy heuristic.
- Offline labels are reconstructed from final pick/ban sets using the project's
  `build_sequence` order, not timestamped human actions.
- The 91m-style snapshots are lagged >= 2 days (leakage finding in
  `reports/research_conclusions_202611.md` §1); same-day games are excluded
  from frequency priors.
- The `forward` split (2026-11) is empty in the current corpus (ends
  2026-10-27); the harness reports that rather than silently filling it.
- A smoke run proves pipeline/runtime only, not any scientific conclusion.
