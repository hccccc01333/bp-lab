{
  "scope": "EXPLORATORY rule distillation; eval on 11-01..11-08; NOT blind intent test",
  "n_train": 8000,
  "mu": 1.0,
  "anchor": 0.5,
  "epochs": 3,
  "overall": {
    "raw": 0.4136,
    "distill": 0.4239,
    "external": 0.4352
  },
  "ban2": {
    "raw": 0.2614,
    "distill": 0.2689,
    "external": 0.3333
  },
  "verdict": "distill > raw on ban2 => rule internalized; compare to external ceiling"
}