{
  "scope": "development set, 86 labeled hands, intent types rule-derived",
  "overall_a05_top3": 0.523,
  "by_intent": [
    {
      "intent_type": "plain",
      "n": 22,
      "top1": 0.227,
      "top3": 0.5,
      "mean_rank": 11.2
    },
    {
      "intent_type": "counter",
      "n": 13,
      "top1": 0.308,
      "top3": 0.615,
      "mean_rank": 6.2
    },
    {
      "intent_type": "combo_pick",
      "n": 13,
      "top1": 0.308,
      "top3": 0.538,
      "mean_rank": 6.7
    },
    {
      "intent_type": "strength_deny",
      "n": 12,
      "top1": 0.25,
      "top3": 0.583,
      "mean_rank": 5.6
    },
    {
      "intent_type": "system_point_deny",
      "n": 8,
      "top1": 0.625,
      "top3": 0.875,
      "mean_rank": 2.2
    },
    {
      "intent_type": "deception",
      "n": 6,
      "top1": 0.167,
      "top3": 0.333,
      "mean_rank": 6.0
    },
    {
      "intent_type": "carry_priority",
      "n": 5,
      "top1": 0.2,
      "top3": 0.4,
      "mean_rank": 17.4
    },
    {
      "intent_type": "gap_fill",
      "n": 5,
      "top1": 0.0,
      "top3": 0.0,
      "mean_rank": 10.6
    },
    {
      "intent_type": "combo_break",
      "n": 1,
      "top1": 1.0,
      "top3": 1.0,
      "mean_rank": 1.0
    },
    {
      "intent_type": "protect",
      "n": 1,
      "top1": 0.0,
      "top3": 0.0,
      "mean_rank": 7.0
    }
  ],
  "interpretation": "low top3 on expert-heavy intents = candidate gap for expert reasoning"
}