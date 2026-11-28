{
  "scope": "DEVELOPMENT-SET exploration; NOT independent blind test",
  "n_rows": 120,
  "n_intent_labeled": 86,
  "shared_repr": "frozen A05 draft_context(40d) -> trainable tanh(40->16) shared layer V",
  "labeling": "rule-based from coach text, no LLM",
  "results": {
    "0.0": {
      "top1": 0.19166666666666665,
      "top3": 0.3833333333333333,
      "mrr": 0.34408078401852277
    },
    "0.25": {
      "top1": 0.19166666666666665,
      "top3": 0.3833333333333333,
      "mrr": 0.34695437630787596
    },
    "0.5": {
      "top1": 0.19166666666666665,
      "top3": 0.375,
      "mrr": 0.3463180275115724
    },
    "1.0": {
      "top1": 0.19166666666666665,
      "top3": 0.39166666666666666,
      "mrr": 0.3441194255610783
    }
  },
  "intent_acc_logo": 0.21814149902385196,
  "verdict": "see report; no_gain if multi-task <= single-task",
  "caveats": [
    "86 labels, 64 intent - underpowered",
    "prototype shared layer, not full A05 weight update",
    "single series, LOGO by game",
    "intent labels are rule-derived weak supervision"
  ]
}