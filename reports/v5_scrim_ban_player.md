{
  "no_player": {
    "top1": 0.26136363636363635,
    "top3": 0.45454545454545453,
    "n_test": 88,
    "dim": 24
  },
  "real_player": {
    "top1": 0.2159090909090909,
    "top3": 0.4090909090909091,
    "n_test": 88,
    "dim": 44
  },
  "bootstrap": {
    "h1": {
      "mean": -0.045454545454545456,
      "ci": [
        -0.07954545454545454,
        -0.011363636363636364
      ]
    },
    "h3": {
      "mean": -0.045454545454545456,
      "ci": [
        -0.10227272727272728,
        0.011363636363636364
      ]
    }
  },
  "scope": "EXPLORATORY: ban head trained purely on 82 scrim games; real player pool/lineups/form from scrim camp.players vs all-zero player dims; split by game; paired cluster bootstrap; no winrate/quality claim; player pool mild temporal leakage identical across arms."
}