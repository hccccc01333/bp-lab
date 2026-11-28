# Research baselines

## A06 — deployed v29np selector

`V29NPPolicy` is a **strict adapter**, not a reimplementation. The deployed
selector is two separate frozen heads served by
`kplbp.rl.selector_runtime.SelectorAssist.topk`:

| phase | checkpoint | head | input dim | candidate pool |
| --- | --- | --- | ---: | --- |
| ban | `runs/selector_v29_ens_ban.pt` | candidate self-attention, 8 seeds | 50 | v12 top-15 ∪ v9 top-15 |
| pick | `runs/selector_v29np_ens_pick.pt` | masked-listwise MLP, 8 seeds | 30 | v12 top-15 ∪ v9 top-15 |

`runs/selector_v31raw_ens_ban.pt` was rolled back on 2026-11-18 and is **not**
the deployed ban head.

```python
from pathlib import Path
from research.baselines import BaselineUnavailable, V29NPPolicy

policy = V29NPPolicy(ckpt_dir=Path("runs"), device="cpu")
policy.fit(train_tasks, val_tasks=None)
if policy.status == "unavailable":
    print(policy.unavailable_reason)  # concrete missing file / symbol
try:
    pred = policy.predict(task)
except BaselineUnavailable as exc:
    print(exc)  # never a heuristic fallback
```

`fit()` does not train: it verifies the real serve-path assets, loads them, and
records `status` (`"ready"` / `"unavailable"`) plus `unavailable_reason`. Pass
`strict=True` to also raise `BaselineUnavailable` from `fit()`. `predict()`
always raises `BaselineUnavailable` when the selector is not genuinely loaded.

### Honest scoring contract

* `pred.candidate_policy == "selector_top15_union"` — the selector is a
  listwise ranker over a restricted pool; it has **no faithful full-legal-pool
  scoring mode**. Full-pool v12 base probabilities are included in
  `pred.meta["base_full_pool_probs"]` and explicitly labelled as *not selector
  scores*.
* `pred.meta["historical_candidate_mask"]` is the 0/1 legal-space mask of the
  actual candidate pool; `pred.meta["rescore_mode"]` states the mode.
* `pred.meta["training_validity"] == "unknown"`: checkpoint metadata carries no
  provenance about the data-validity policy used to train the selector.
* Illegal heroes are always dropped before probabilities are normalised.

See `docs/RESEARCH_LAB_V1_V29NP.md` for the feasibility verdict, the exact
asset list, what the historical 35.6% number measures, and the conditions for
A06 to be `verified` rather than `pending_reproduction`.
