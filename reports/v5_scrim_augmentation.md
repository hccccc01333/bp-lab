{
  "kpl_only": {
    "top1": 0.2296969696969697,
    "top3": 0.4527272727272727,
    "n_test": 1650,
    "n_train_pick": 1150
  },
  "kpl_plus_scrim": {
    "top1": 0.2309090909090909,
    "top3": 0.4612121212121212,
    "n_test": 1650,
    "n_train_pick": 1960
  },
  "bootstrap": {
    "_boot_h1": {
      "mean": 0.0012121212121212121,
      "ci": [
        -0.005696654611211573,
        0.008333333333333333
      ]
    },
    "_boot_h3": {
      "mean": 0.008484848484848486,
      "ci": [
        -0.0006098496184348346,
        0.017950000000000004
      ]
    }
  },
  "scope": "EXPLORATORY data-augmentation: scrim pick hands added to train only; KPL val/test identical; pick selector Top-3; paired bootstrap by game; no winrate/quality claim"
}