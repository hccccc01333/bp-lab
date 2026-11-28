{
  "scope": "EXPLORATORY masked distillation; eval 11-01..11-08; NOT blind test",
  "n_train": 8000,
  "epochs": 8,
  "anchor": 0.3,
  "mu": 1.0,
  "overall": {
    "raw": 0.4136,
    "distill": 0.4159,
    "external": 0.4352
  },
  "ban2": {
    "raw": 0.2614,
    "distill": 0.2689,
    "external": 0.3333
  },
  "verdict": "masked KL vs 133d MSE; did it close gap to external ceiling 0.333?"
}