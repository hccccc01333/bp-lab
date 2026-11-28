# P2 masked policy-gradient scorers for the unified KPL BP benchmark

**MECHANISM TEST ONLY: proxy reward, no credible value model, no OPE.**
Nothing in this note claims a win-rate improvement.

## Deliverables

| file | purpose |
| --- | --- |
| `src/kplbp/bench/algo_policy_rl.py` | two registered scorers (`masked_ppo`, `masked_ppo_bc_warm`), their tiny CPU torch policy, the transparent proxy reward, the closed-form BC warm start and in-memory caches |
| `docs/bench_p2_policy_rl.md` | this note: contract, controlled pair, reward construction, leakage discipline, measured verification, honest limitations |

No existing file was modified. In particular `algorithms.py`, `tasks.py`,
`runner.py`, `algo_imitation.py` and all reports are untouched. No output/model
file is written: all fitted state lives on the in-memory `AlgorithmContext`.

## Registration / integration (one-line follow-up, out of scope here)

The names exist in the registry only after this module is imported. The runner
imports `kplbp.bench.algorithms` but does not auto-import sibling modules. The
integrator must add, in `runner.py` (or `algorithms.py`):

```python
import kplbp.bench.algo_policy_rl  # noqa: F401 -- registers P2 policy scorers
```

Without that line the names are absent from `--algorithms` and the manifest.
It is also worth adding both names to
`runner._negative_results()["proxies_explicitly_labelled"]`; that edit was
outside this write scope. Both scorers are registered with `surrogate=True`
and the caveat string starts with the exact phrase
`MECHANISM TEST ONLY: proxy reward, no credible value model, no OPE`.

## Scorer contract

Each scorer is `(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray`
of length `n_heroes`, produced through `algorithms.legal_probs`: exactly zero
mass on illegal heroes, strictly positive mass on legal heroes, legal mass
summing to one. The action mask is applied by setting illegal logits to `-1e4`
before `log_softmax` inside the policy *and* by the harness's
legal-renormalising post-processing; old and new log-probabilities for the PPO
ratio use the same mask.

## Controlled pair and reward

### Shared by both arms

* **Data.** Whole matches from a shallow copy of `ctx.builder` whose `.games`
  are restricted to `date < min(ctx.train_cutoff, as_of_date − 2 days,
  2026-09-01)`. The benchmark's own `TaskBuilder.build` reconstructs the
  decisions (same `build_sequence` convention as `masked_bc`). Defaults: at
  most 800 matches, at most **6,000 decisions**. No same-day or later game can
  enter a fit; if a task with an earlier `as_of_date` appears later, a
  tighter-cutoff model is refitted.
* **Features.** The 16 `DraftObservation.global_features` plus 2 contextual
  scalars `log1p(trailing pick volume)`, `log1p(trailing ban volume)` from
  `ctx.window_counts(cutoff, phase)` — the same 18-d context used by the P1
  controlled pair. Hero identity is a learned 16-d ID embedding; no
  hand-crafted per-hero features enter the policy.
* **Network / schedule.** `Embedding(H,16) -> Linear(34,32) -> Tanh ->
  Linear(32,1)` (34 = 16-d embedding + 18-d context), Adam lr 3e-4,
  weight decay 1e-5, clip ε=0.2, entropy bonus 0.005, 2 rollout rounds × 2
  epochs × 18 minibatches of 256 = **72 optimizer updates**. Fixed seed
  (`ctx.p2_seed` or `task.spec.seed`), no CUDA, ambient torch RNG state and
  thread count restored after every fit. The 91m snapshot is not a model
  input; only its mandated ≥2-day lag is enforced.

### Transparent proxy reward (no learned critic)

For a training decision with legal set `L`, acting side `s` and score
difference `Δ`:

```
own = picks(s), opp = picks(other side)
p(a) = ctx.proxy_game_win semantics:
         sigmoid(3*(strength(side_with_a) - strength(other)) + 0.08*Δ)
       strength(heroes) = mean(meta_pick_rate[heroes])  (0.35 if empty)
pick:  r_pick(a)  = p(own + [a])
ban:   r_ban(a)   = ctx.proxy_game_win(own, opp, s, Δ)
                    - p(opp + [a])                     # denial value
A_proxy(a) = clip((r(a) - mean_{j in L} r(j)) * scale, -4, 4)
logq(a)    = log smoothed P(coach action = a | phase, side, game bucket)
A_coach(a) = logq(a) - mean_{j in L} logq(j)
A(a)       = clip(A_proxy(a) + 0.25 * clip(A_coach(a), -3, 3), -4, 4)
```

`scale` is a single global constant derived from the empirical standard
deviation of legal-action proxy values (clipped to [1, 50]); it is a unit
conversion, not a learned value function. `q` is a smoothed count table over
logged coach actions with a table-meta-rate prior (α=20). The `ctx.proxy_game_win`
call anchors the payoff to the harness proxy; the remaining per-hero values
use its algebraically identical vectorised closed form. A dedicated probe
over 30 real tasks × all legal actions measured **max absolute difference
0.0** between the vectorised values and direct `ctx.proxy_game_win` calls.

PPO update for an on-policy action `a` sampled from the masked policy:

```
ratio = exp(logπ_new(a|s) - logπ_old(a|s))
L_clip = min(ratio*A(a), clip(ratio, 1-0.2, 1+0.2)*A(a))
loss   = -mean(L_clip) - 0.005 * mean(entropy over legal actions)
```

The baseline is the legal-action mean of the *same transparent proxy*, not a
fitted critic. This is a one-step contextual-bandit reconstruction of each
offline decision (no self-play, no league, no multi-step credit assignment).

### `masked_ppo` vs `masked_ppo_bc_warm` — initialization is the only difference

Both arms run the **same 72 PPO updates** with the same data, features,
network, seed, reward and optimizer. The warm arm replaces random output-layer
weights with a **closed-form supervised BC fit**: ridge regression of the
policy's output layer onto the centred log likelihood of the logged coach
action, computed on the same training decisions with the frozen body (up to
800 decisions, ~80k legal action pairs, ridge 1e-3). This BC initialization
consumes **zero optimizer steps**, so the total update budget is identical and
no arm gets extra training. The only designed difference is the initial
policy weights. `masked_bc` (P1, `algo_imitation.py`) is the untouched
supervised anchor; it is not reimplemented, imported or modified here.

## Measured verification (Windows CPU, torch 2.14.0+cpu)

Real `TaskBuilder` build: `split=test`, `bo=0`, `ban_count=0`,
`sample_limit=80`, `seed=42` → 80 decisions, 165 games considered, 133 heroes;
`ctx.train_cutoff=2026-09-01`. First call includes train-row reconstruction +
fit; inference statistics exclude the first call (79 decisions).

| scorer | build s | fit s | first call s | infer mean / p95 / max ms | top1 | top3 | NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `masked_ppo` | 12.291 | 6.482 | 18.813 | 2.78 / 4.96 / **5.70** | 0.0625 | 0.0625 | 4.7161 |
| `masked_ppo_bc_warm` | 12.834 | 3.797 | 16.674 | 2.45 / 3.35 / **5.39** | 0.0000 | 0.0250 | 4.8470 |
| `masked_bc` (anchor, untouched) | – | – | 65.601 | 5.02 / 8.52 / 17.65 | 0.1000 | 0.1125 | 4.3999 |

* **Contract checks** over all 80 × 2 scored decisions: output shape
  `(133,)` everywhere; max illegal mass **0.0**; max `|sum(legal) − 1|`
  `4.44e-16` (`masked_ppo`) and `3.33e-16` (`masked_ppo_bc_warm`); minimum
  legal mass `4.22e-3` and `2.41e-4`.
* **Determinism:** fresh context with the same seed reproduced bitwise
  identical probability vectors on the probed decisions for both arms
  (`max_abs_diff = 0.0`).
* **Budgets:** worst first call 18.8 s (< 3 min); worst single-decision
  inference 5.7 ms and worst p95 5.0 ms (< 20 ms). An earlier draft measured
  68–78 s build and 41.6 ms p95 inference (default torch thread dispatch);
  vectorising the proxy and pinning the one-row forward pass to one thread
  removed both breaches without changing the reward or the model.
* **Probe result (not a conclusion):** on these 80 decisions neither PPO arm
  reached the `masked_bc` anchor on top-1/top-3/NLL; the BC-warm arm was the
  weakest. This is reported, not spun: it is a mechanism observation under a
  proxy reward on a small sample.

## What these results cannot prove

* **No win-rate improvement claim.** The reward uses lineup-strength proxy
  values and logged coach-action likelihood; neither is a real win label.
  An advantage on the proxy is not decision quality (代理上的优势不等于真实决策质量).
* **No credible value model and no OPE.** There is no learned critic; the
  baseline is a legal-action mean of the proxy. Prior trajectory IPS has
  ESS ≈ 1–2 / 165 (collapsed), so no off-policy evaluation is credible here.
* **Top-1 / Top-3 / NLL measure agreement with a reconstructed label**, not
  decision quality. The corpus stores final pick/ban *sets*; the "coach
  action" is slot `k` of `build_sequence`, not a human timestamp. This
  reconstruction bias is shared with `masked_bc` and must be held constant.
* **The 80-decision, single-seed probe has no confidence interval and no
  significance test.** The observed ordering is not evidence that PPO is
  universally worse than BC, nor that BC warm start helps or hurts.
* **The controlled pair isolates initialization, not "more training".**
  Both arms have the same 72-update budget; the warm arm's BC fit is
  closed-form and zero-step, which is a deliberate design choice, not a
  validated replication of the deployed selector.
* **Not the deployed model.** `SelectorAssist`, `SeqBlendRuntime`, v9
  ensemble, frozen checkpoints, player/relation/91m features and temperature
  fit are absent. Numbers are not comparable to deployed-selector metrics.
* Hyperparameters (clip 0.2, entropy 0.005, 72 updates, ridge 1e-3) were not
  selected by validation; the ≥2-day snapshot lag and the train cutoff are
  enforced, but the whole-corpus hero action space and reconstruction template
  remain corpus-derived. A long benchmark run keeps one stale model per
  cutoff (no online updates).
* The runner's manifest still needs the integration line and the surrogate
  label list update described above; until then these scorers will not appear
  in CLI runs even though `run_algorithm` works after an explicit import.
