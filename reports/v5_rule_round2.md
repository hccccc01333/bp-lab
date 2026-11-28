{
  "scope": "EXPLORATORY rule round 2; leave-one-series; 880 hands; NOT blind intent test",
  "baseline": "D3 (combo=partner+role)",
  "results": {
    "D3_baseline": {
      "overall": 0.4328125,
      "ban2": 0.3350694444444444,
      "pick1": 0.4548611111111111,
      "ban1": 0.48958333333333337
    },
    "counter_right_lane": {
      "overall": 0.4354166666666667,
      "ban2": 0.3350694444444444,
      "pick1": 0.4548611111111111,
      "ban1": 0.49609375,
      "best_w": 1.0
    },
    "combo_bind": {
      "overall": 0.4328125,
      "ban2": 0.3350694444444444,
      "pick1": 0.4548611111111111,
      "ban1": 0.48958333333333337,
      "best_w": -1.0
    },
    "delayed_strong": {
      "overall": 0.434375,
      "ban2": 0.3350694444444444,
      "pick1": 0.4600694444444444,
      "ban1": 0.48958333333333337,
      "best_w": 0.5
    },
    "mechanism_counter": {
      "overall": 0.43802083333333336,
      "ban2": 0.34375,
      "pick1": 0.4548611111111111,
      "ban1": 0.49609375000000006,
      "best_w": 0.5
    },
    "opposite_ban_blue": {
      "overall": 0.4354166666666667,
      "ban2": 0.3350694444444444,
      "pick1": 0.4548611111111111,
      "ban1": 0.49609375000000006,
      "best_w": 2.0
    },
    "crossgame_lock": {
      "overall": 0.43333333333333335,
      "ban2": 0.3350694444444444,
      "pick1": 0.4548611111111111,
      "ban1": 0.49088541666666663,
      "best_w": 0.5
    }
  },
  "n_components_tested": 6,
  "multiple_comparisons": "6 components x 4 weights; Bonferroni alpha~0.004",
  "verdict": "components with overall > baseline are candidates; all exploratory"
}