{
  "scope": "DEVELOPMENT-SET exploration; NOT independent blind test",
  "n_rows": 120,
  "chosen_mu": [
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0
  ],
  "by_stage": {
    "overall": {
      "injected": 0.44999999999999996,
      "base": 0.43333333333333335,
      "delta": 0.016666666666666673
    },
    "ban2": {
      "injected": 0.3333333333333333,
      "base": 0.3055555555555555,
      "delta": 0.02777777777777778
    },
    "pick1": {
      "injected": 0.47222222222222227,
      "base": 0.4444444444444445,
      "delta": 0.02777777777777778
    },
    "ban1": {
      "injected": 0.75,
      "base": 0.75,
      "delta": 0.0
    }
  },
  "ban2_bootstrap": {
    "mean": 0.013113888888888882,
    "ci_low": 0.0,
    "ci_high": 0.055555555555555525
  },
  "verdict": "no_gain if CI crosses 0; exploratory otherwise",
  "caveats": [
    "single series 6 games, 86 labels",
    "rules hand-coded from coach framework",
    "mu chosen on train games only",
    "ban2 n small"
  ]
}