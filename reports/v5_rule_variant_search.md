{
  "scope": "EXPLORATORY rule-description search; DEV set only; NOT blind test",
  "n_rows": 120,
  "games": [
    1,
    2,
    3,
    4,
    5,
    6
  ],
  "results": {
    "D0_baseline": {
      "overall": 0.44999999999999996,
      "ban2": 0.3333333333333333,
      "pick1": 0.47222222222222227,
      "mus": [
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "D1_gap_weak": {
      "overall": 0.42500000000000004,
      "ban2": 0.27777777777777773,
      "pick1": 0.4444444444444445,
      "mus": [
        1.0,
        1.0,
        0.0,
        1.0,
        1.0,
        0.0
      ]
    },
    "D2_gap_strength": {
      "overall": 0.42500000000000004,
      "ban2": 0.27777777777777773,
      "pick1": 0.4444444444444445,
      "mus": [
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0
      ]
    },
    "D3_combo_role": {
      "overall": 0.4666666666666666,
      "ban2": 0.38888888888888884,
      "pick1": 0.47222222222222227,
      "mus": [
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "D4_jungle_high": {
      "overall": 0.4166666666666667,
      "ban2": 0.27777777777777773,
      "pick1": 0.4166666666666667,
      "mus": [
        1.0,
        1.0,
        1.0,
        2.0,
        1.0,
        0.0
      ]
    },
    "D4_adc_high": {
      "overall": 0.4083333333333334,
      "ban2": 0.27777777777777773,
      "pick1": 0.38888888888888884,
      "mus": [
        1.0,
        1.0,
        0.0,
        2.0,
        1.0,
        0.0
      ]
    },
    "D5_gap_up": {
      "overall": 0.4666666666666666,
      "ban2": 0.38888888888888884,
      "pick1": 0.47222222222222227,
      "mus": [
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0
      ]
    },
    "D5_combo_up": {
      "overall": 0.4166666666666667,
      "ban2": 0.24999999999999997,
      "pick1": 0.4444444444444445,
      "mus": [
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0
      ]
    },
    "D5_carry_down": {
      "overall": 0.44166666666666665,
      "ban2": 0.3333333333333333,
      "pick1": 0.4444444444444445,
      "mus": [
        2.0,
        2.0,
        1.0,
        2.0,
        2.0,
        2.0
      ]
    },
    "D6_no_fill": {
      "overall": 0.44999999999999996,
      "ban2": 0.3333333333333333,
      "pick1": 0.47222222222222227,
      "mus": [
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0
      ]
    }
  },
  "top_candidate": "D3_combo_role",
  "top_candidate_ban2_bootstrap": {
    "mean": 0.08341527777777778,
    "ci_low": 0.041666666666666685,
    "ci_high": 0.125
  },
  "verdict": "exploratory upgrade candidate; needs independent blind recheck before adoption",
  "discipline": "variants+mu chosen on train games, LOGO eval; no post-hoc metric swap"
}