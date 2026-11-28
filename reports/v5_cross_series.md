{
  "scope": "EXPLORATORY cross-series validation; 11-01..11-08, OOS for A05; NOT blind intent test",
  "n_rows": 880,
  "n_series": 8,
  "perf": {
    "v0": {
      "overall": 0.42916666666666664,
      "ban2": 0.32291666666666663,
      "pick1": 0.4548611111111111
    },
    "D3": {
      "overall": 0.4328125,
      "ban2": 0.3350694444444444,
      "pick1": 0.4548611111111111
    }
  },
  "mus": {
    "v0": [
      1.0,
      1.0,
      1.0,
      1.0,
      1.0,
      1.0,
      1.0,
      1.0
    ],
    "D3": [
      1.0,
      1.0,
      1.0,
      1.0,
      1.0,
      1.0,
      1.0,
      1.0
    ]
  },
  "D3_minus_v0_ban2_bootstrap": {
    "mean": 0.0718404662573361,
    "ci_low": 0.04543997668997671,
    "ci_high": 0.09848484848484845
  },
  "mismatch_count": 124,
  "verdict": "cross-series robustness of rule signal; exploratory"
}