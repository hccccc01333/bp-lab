# P2 discrete offline-RL mechanism-test scorers

## Deliverables

| file | purpose |
| --- | --- |
| `src/kplbp/bench/algo_offline_rl.py` | three registered scorers + one shared data pipeline / network / optimizer budget / lazy caches |
| `docs/bench_p2_offline_rl.md` | this note: reward construction, controlled design, measured verification, explicit non-claims |

No existing file was modified. `algorithms.py`, `runner.py`, `tasks.py`,
`algo_imitation.py` and all reports are untouched; `masked_bc` is used only as
an already-registered comparison anchor. The working tree's pre-existing
uncommitted user changes were left alone.

## Registration / integration (required one-line follow-up, out of scope here)

The registry contains these names only **after `algo_offline_rl` is imported**.
The runner imports `kplbp.bench.algorithms` but does not auto-import sibling
modules. The integrator must add, in `runner.py` (or `algorithms.py`):

```python
import kplbp.bench.algo_offline_rl  # noqa: F401 -- registers P2 offline-RL scorers
```

Without that line the three names are absent from `--algorithms` / the manifest.
Measured registry size: 7 before import, 10 after (with no other P1 modules
loaded). It is also worth adding the three names to
`runner._negative_results()["proxies_explicitly_labelled"]` when the runner is
next edited; that edit was outside this write scope. Each of the three is
registered with `surrogate=True` and the verbatim caveat
**"MECHANISM TEST ONLY: proxy reward, no credible value model, no OPE"**.

## Scorers

All three satisfy the harness contract: `(task, ctx) -> np.ndarray` of length
`n_heroes`, zero mass on illegal actions, strictly positive mass summing to one
on legal actions, produced through `algorithms.legal_probs`.

| name | objective (the ONLY difference between arms) |
| --- | --- |
| `discrete_iql` | `smooth_l1(Q(s,a), r + gamma*V(s'))` with `V` trained as the `tau=0.7` expectile of `Q(s,a_data) - V(s)`; policy = AWR-weighted BC with weights `exp(clip(A/beta, ±10))`, `A = Q(s,a_data) - V(s)`, normalized by batch mean |
| `discrete_cql` | **identical to IQL plus** `alpha*(logsumexp_{a legal} Q(s,a) - Q(s,a_data))`, `alpha = 1.0` fixed a priori |
| `td3_bc_discrete` | same Q TD loss and same V head, policy = `-E_{a~pi}[Q(s,a)] + lambda*NLL(pi, a_data)`, `lambda = 1.0` fixed a priori (discrete analogue of the TD3+BC actor loss) |

Constants (fixed, not tuned on test): `gamma=0.5`, `tau=0.7`, `beta=1.0`,
`alpha=1.0`, `lambda=1.0`, `reward_scale=10`, `V_loss_weight=0.5`, `EPOCHS=20`,
`BATCH_SIZE=256`, Adam `lr=5e-3`, `weight_decay=1e-5`. No target network, no
double-Q, no CUDA, no DataLoader workers.

### Shared scaffolding (controlled comparison)

* **Data**: shallow copy of the real `ctx.builder` whose `.games` are restricted
  to `date < min(ctx.train_cutoff, as_of_date - 2 days, 2026-09-01)`; at most
  320 whole matches sampled by a seed-derived NumPy generator, then whole-game
  trajectories kept until the 6,000-decision cap (a random row sample would
  break `s -> s'` transitions). Measured: 1,217 eligible games → **5,994**
  reconstructed decisions (last game that would cross the cap was skipped).
* **Features**: per decision the 16 `DraftObservation.global_features` plus the
  same two leak-free contextual scalars `log1p(trailing pick volume)` and
  `log1p(trailing ban volume)` from `ctx.window_counts(cutoff, phase)`; width 18,
  numerically identical to `masked_bc`'s conditional context.
* **Network / optimizer**: one `_HeroScoreNet` (`Embedding(H,16)` +
  `Linear(34,32)-Tanh-Linear(32,1)`) for Q, an independent instance for policy
  logits, and a tiny `_StateValueNet` for V. Same class, same construction seed,
  one Adam over the same parameter set and the same epoch/batch budget for all
  three. A single `_fit_bundle(kind, ...)` branches only at the loss terms:
  - IQL vs CQL isolates the CQL regularizer (V head, Q backup, policy head and
    all data are byte-identical; only `alpha` is nonzero for CQL);
  - IQL vs TD3+BC isolates the policy objective (same Q/V nets).
* **Inference**: policy logits → the harness `legal_probs` softmax, identical
  post-processing to `masked_bc` (which re-softmaxes its sigmoid-trained logits).

### Offline reward construction (transparent proxy)

The reward is computed per reconstructed decision from
`ctx.proxy_game_win` (a meta-rate lineup win proxy), never from a trained value
model or an OPE estimator. For acting side `s`, opponent `o`, current proxy
`p0 = proxy_game_win(own, opp, s, blue_minus_red_score)`:

```
pick action h:  r = 10 * ( proxy_game_win(own+[h], opp, s, d) - p0 )
ban  action h:  r = 10 * ( p0 - proxy_game_win(own, opp+[h], s, d) )
```

i.e. the proxy improvement from adding the hero, or the denial value from the
opponent gaining it. Measured reward range on the training rows:
`mean=-0.0198`, `min=-4.5200`, `max=3.7545`. The negative mean is expected:
adding a below-average-meta hero can lower the proxy. These rewards are dense,
per-step, and cheap; they are **not** terminal win labels, and `Q`/`A` on them
are not decision quality. `ctx.proxy_game_win` is the only reward source; the
logged coach action enters solely through the supervised BC/AWR term.

### Leakage discipline

* Effective cutoff is `min(ctx.train_cutoff, as_of_date - snapshot_lag_days,
  2026-09-01)` with `snapshot_lag_days >= 2`. Verified on real builder rows:
  maximum training date `2026-08-13` for a `2026-10` task (cutoff `2026-09-01`).
* Probing an earlier-dated task (`as_of_date=2024-01-01`) on the same context
  moved the fitted cutoff to `2023-12-30`, confirming the tighter refit path.
* One model per `(kind)` is cached on `ctx`; an older-cutoff model is reused
  only when it is strictly earlier than the new safe cutoff.
* When `ctx.builder is None` or no eligible rows exist, a deterministic meta
  prior is returned and `task.meta["p2_offline_rl_fallback"]` is set.
* No model files are written; all fitted state is in memory on `ctx`.

## Measured verification

Platform: Windows CPU, Python 3.12.10, torch 2.14.0+cpu, `CUDA=False`.
Real `TaskBuilder`, `split=test`, `bo=0`, `ban_count=0`, `sample_limit=300`,
`seed=42` (165 games considered → 300 decisions). First call includes risk-free
row reconstruction + fit; `infer_*` excludes it (299 subsequent decisions).
`masked_bc` was loaded from the untouched `algo_imitation` module as the anchor.

| scorer | build s | fit s | first call s | infer mean / p95 / max ms | max illegal mass | max \|legal sum − 1\| | min legal mass | top1 | top3 | NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `discrete_iql` | 15.33 | 29.63 | 45.07 | 1.41 / 2.29 / 3.85 | 0.0 | 4.44e-16 | 3.39e-08 | 0.0067 | 0.0667 | 7.5974 |
| `discrete_cql` | 16.35 | 32.08 | 48.54 | 1.55 / 2.80 / 8.98 | 0.0 | 4.44e-16 | 1.86e-08 | 0.0167 | 0.0500 | 8.2659 |
| `td3_bc_discrete` | 15.75 | 29.19 | 45.06 | 1.59 / 3.07 / 12.37 | 0.0 | 4.44e-16 | 2.79e-08 | 0.0033 | 0.0533 | 7.7297 |
| `masked_bc` (existing anchor) | – | – | 53.33 | 4.73 / 8.85 / 19.86 | 0.0 | 4.44e-16 | 1.05e-03 | 0.0467 | 0.0967 | 4.4738 |

Budgets: worst fit 32.08 s ≪ 180 s; worst inference 12.37 ms ≪ 20 ms per
decision for all three new scorers (the 19.86 ms max belongs to the pre-existing
`masked_bc` arm, not to this deliverable). Contract holds on all 900 new
decisions: illegal mass exactly 0, mass error ≤ 4.44e-16, every legal mass > 0.
Determinism: after evicting the cache on the same context and refitting with the
same seed, probability vectors were **bitwise identical** (`max |Δ| = 0.0`) for
all three scorers. Shape `(133,)` on every decision. `torch.cuda.is_available()`
was `False`; no scorer calls CUDA.

### Explicit comparison with `masked_bc`

On this 300-decision test probe every offline-RL arm is **worse** than the
supervised anchor on all three reported metrics: IQL top-3 0.0667 vs 0.0967
(Δ = −0.030), CQL 0.0500 (Δ = −0.047), TD3+BC 0.0533 (Δ = −0.043); NLL 7.60 /
8.27 / 7.73 vs 4.47. The PRereg H1 ("IQL Top-3 > masked_bc") is therefore
**not supported by this probe** — it would be a FAIL if these numbers were the
registered run (no clustered bootstrap was run here, so no CI is claimed). The
mechanism still ran as designed: all three produce legal-normalized
distributions, CQL differs from IQL only by the penalty term, and the objective
differences are the only systematic difference among the three arms.

Honest reading of the gap: the proxy reward rewards meta-rate lineup strength,
which is only loosely related to the reconstructed coach action; AWR/Q-gradient
policy updates therefore sharpen probability onto proxy-high heroes (min legal
mass ~1e-8 vs ~1e-3 for BC), inflating NLL without improving ranking. This is a
negative instrument observation, not evidence that offline RL is generally
inferior — the proxy reward, reconstructed labels and tiny feature set are all
part of the treatment.

## What these results cannot prove

* **No win-rate claim.** These are `surrogate=True` mechanism tests. The reward
  is a fixed meta-rate lineup proxy (`ctx.proxy_game_win`), not a trained or
  calibrated value model; there is no credible OPE (trajectory IPS ESS is
  1–2/165 in prior work). `Q`, `V` and advantages on this reward are not
  probabilities of winning and must not be interpreted as such.
* **CQL's lower-bound guarantee does not transfer.** It requires coverage and a
  correctly tuned `alpha`; `alpha=1.0` was fixed a priori, not selected by OPE,
  and the log's support is narrow. IQL's `tau=0.7` expectile and the TD3+BC
  `lambda` are likewise unvalidated.
* **No deployment comparison.** The deployed selector (`SelectorAssist`,
  `SeqBlendRuntime`, v9 ensemble, checkpoints, player/91m/capability features)
  is not wired. Top-3 here is only agreement with a *reconstructed* coach slot,
  not comparable to the deployed Top-3 range (~0.35–0.50) or to online results.
* **Reconstructed labels.** The corpus stores final pick/ban sets, not human
  timestamps; "coach action" is slot `k` of `build_sequence`, identical to
  `TaskBuilder` and to `masked_bc`, but not a human decision time.
* **Single probe.** 300 test decisions, one seed, one split, one proxy reward,
  no paired cluster bootstrap or multi-seed replication was produced here. The
  table is a pipeline/mechanism check, not a hypothesis test; the three names
  must be run through `runner.py` with seeds 42/43 and paired CIs before any
  preregistered H1–H4 verdict is written.
* **Data-selection caveat on the anchor.** The three new scorers intentionally
  keep whole games (5,994 rows) so `s -> s'` transitions are valid; `masked_bc`
  uses a random `sample_limit` draw of 6,000 rows. Features, network, seed and
  feature post-processing match, but the row subsets are not byte-identical, so
  the comparison is controlled up to that unavoidable trajectory-integrity
  difference.
* No output files are written by the module; the runner integration line and the
  manifest's `proxies_explicitly_labelled` update remain the integrator's job.
