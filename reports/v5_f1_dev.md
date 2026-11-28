{
  "scope": "DEVELOPMENT-SET exploration on reviewed 11-01 series; NOT independent blind test",
  "n_hands": 120,
  "n_labeled": 86,
  "games": [
    1,
    2,
    3,
    4,
    5,
    6
  ],
  "E00_top1": 0.225,
  "E00_top3": 0.43333333333333335,
  "chosen_lambdas": [
    0.0,
    0.0,
    0.0,
    4.0,
    0.0,
    0.0
  ],
  "F1_top1_mean": 0.225,
  "F1_top3_mean": 0.42500000000000004,
  "F1_minus_E00_top3": -0.008333333333333304,
  "cluster_bootstrap_F1_minus_E00_top3": {
    "mean": -0.00019833333333333207,
    "ci_low": -0.016666666666666663,
    "ci_high": 0.016666666666666663,
    "bonferroni_note": "2 primary comparisons (rerank, discovery); alpha=0.025 each"
  },
  "discovery": {
    "K": 10,
    "eligible": 33,
    "expert_surfaced": 6,
    "random_surfaced": 4
  },
  "shuffled_top3": 0.42500000000000004,
  "features": [
    "carry_threat",
    "combo_completion",
    "combo_denial",
    "role_gap_fill",
    "role_scarcity",
    "strength",
    "own_used_deny",
    "opp_used_available",
    "ban_budget_pressure",
    "mechanism_counter"
  ],
  "caveats": [
    "single series, 6 games, 86 labels -- severely underpowered",
    "lambda grid search on train games only; LOGO eval",
    "coach actions outside env rule 6.2 handled as ground truth (23 mismatches logged in rebuild)",
    "no independent blind test; exploratory only (prereg section 6)"
  ]
}