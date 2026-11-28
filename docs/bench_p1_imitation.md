# P1 imitation / sequence algorithms for the unified KPL BP benchmark

## Deliverables

| file | purpose |
| --- | --- |
| `src/kplbp/bench/algo_imitation.py` | three registered scorers + their tiny CPU torch models, data pipeline and lazy caches |
| `docs/bench_p1_imitation.md` | this note: contract, controlled comparison, leakage policy, measured verification, honest caveats |

No existing file was modified. In particular `algorithms.py`, `runner.py`, `tasks.py`
and all reports are untouched.

## Registration / integration (required one-line follow-up, out of scope here)

The registry only contains these scorers **after `algo_imitation` is imported**;
the runner imports `kplbp.bench.algorithms` but does not auto-import sibling
modules. The integrator must add, in `runner.py` (or `algorithms.py`):

```python
import kplbp.bench.algo_imitation  # noqa: F401 -- registers P1 imitation scorers
```

Without that line the names are absent from `--algorithms` / the manifest.
Measured: registry size 7 before the import, 10 after. It is also worth adding
the three names to `runner._negative_results()["proxies_explicitly_labelled"]`
when the runner is next edited; that edit was outside this write scope.

## Scorers

All three satisfy the harness contract: `(task, ctx) -> np.ndarray` of length
`n_heroes`, zero mass on illegal actions, strictly positive mass summing to one
on legal actions, produced through `algorithms.legal_probs`.

### Shared conditional features and data (identical for all three)

* Training rows are reconstructed with the **real** `ctx.builder.build(...)` on a
  shallow copy of the builder whose `.games` are restricted to
  `date < min(ctx.train_cutoff, as_of_date - 2 days, 2026-09-01)`. Copying keeps
  whole matches together (so fearless/global-BP reconstruction is unchanged) and
  never mutates the shared builder.
* Defaults: at most 800 games (whole matches, seed-sampled), at most 6,000
  reconstructed decisions (`TaskSpec(split="train", bo=0, ban_count=0,
  sample_limit=6000, seed=…)`).
* Per-decision context = the 16 `DraftObservation.global_features` + 2 contextual
  scalars `log1p(trailing pick volume)`, `log1p(trailing ban volume)` obtained
  from `ctx.window_counts(cutoff, phase)`, i.e. from `builder.frequency_cube`
  indexed strictly before the cutoff. Dimension 18.
* Hero representation is a **learned `nn.Embedding(hero_id)`** (dim 16). No
  handcrafted hero features are used: table meta pick/ban rates and role one-hot
  are deliberately excluded from every P1 model input. This avoids inheriting
  the whole-corpus meta-rate contamination present in `hero_features`.
* Small MLP: `Linear(34, 32) -> Tanh -> Linear(32, 1)` for the controlled pair.
  Adam, lr 5e-3, weight decay 1e-5, 24 epochs, batch 256, CPU only, no CUDA.
  `torch.manual_seed(seed)` before every construction; the ambient RNG state is
  restored afterwards.

### `listnet_hero_id` — listwise

ListNet top-one probability over the legal list. With one expert action the
ground-truth top-one distribution is soft, not a delta:

```
y_j = 1{j = expert} on legal j;   q = softmax(y over legal)
q_expert = e / (e + n_legal - 1)
p = softmax(logits over legal)
loss = -(q * log p).sum()      # one scalar per decision, batch-meaned
```

### `masked_bc` — pointwise (controlled baseline)

```
loss = (BCEWithLogits(logits, y) * mask).sum(1) / mask.sum(1)   # batch-meaned
```

**The loss is the only difference** from `listnet_hero_id`: same builder, row
sampling, `TaskSpec`, reconstruction, 18-d context, embedding, MLP, seed,
optimizer, epochs, batch size and inference post-processing (raw logits ->
`legal_probs`). The two code paths share `_fit_model` with a single `kind`
branch at the loss call. Any top-1/top-3/NLL delta between them is therefore a
listwise-vs-pointwise loss effect, not a feature or data effect.

### `behavior_transformer` — multi-mode imitation

`K` learned hero prototypes (dim 16), `K in {2, 4, 8}`, default 4; override with
`ctx.p1_behavior_k`. Small torch module:

1. `pi = softmax(gate(context))` over K prototypes.
2. Prototype-conditional legal categoricals `log_softmax(E @ P_k.T / sqrt(d))`;
   mixture `log_proto = logsumexp_k(log p_k + log pi_k)`.
3. Straight-through hard selection of one mode, then a refinement MLP on
   `[E_j; selected_prototype; context]` giving `logits = log_proto + refine`.
4. Objective: `listwise_ListNet_CE(logits) + 0.5 * listwise_ListNet_CE(log_proto)`.

No transformer attention stack, no pretrained weights, no GPU. Prototype
identities are permutation-unidentifiable; K was not selected by validation.

## Leakage discipline

* Per decision with `as_of_date = d`, all training games have
  `date <= d - 2 days` (the benchmark's 91m snapshot-lag policy from
  `research_conclusions` §1) and `date < ctx.train_cutoff` and
  `date < 2026-09-01` (train split). No same-day or later game can inform a fit.
* The 91m snapshot itself is **not used as a model input**; only its mandated
  lag rule is enforced on game rows.
* A single model per `(kind, K)` is cached on `ctx` and reused. Reusing a model
  fitted with an *older* cutoff is safe; if a task with an earlier `as_of_date`
  appears later, a tighter-cutoff model is refitted. Verified: probing a
  2024-01-01 decision after a 2026-10 task moved the effective cutoff to
  `2023-12-30`.
* Volume features come from a cumulative cube indexed at the training cutoff,
  so they never include post-decision games. Inference reuses the training-cutoff
  volume (keeps train/test features consistent; it does not adapt to the
  decision's recent meta).
* When `ctx.builder is None` (synthetic smoke runs) or no eligible train rows
  exist, a deterministic table meta prior is used and `task.meta["p1_imitation_fallback"]`
  is set. This path is not used for real builder-backed runs.

## Measured verification (Windows CPU, torch 2.14+cpu, verification pinned to 1 thread)

Real `TaskBuilder` build: `split=test`, `bo=0`, `ban_count=0`, `sample_limit=80`,
`seed=42` (165 games considered). First call includes train-row reconstruction +
fit; `infer_ms` excludes that first call (79 subsequent decisions).

| scorer | build s | fit s | fit+first call s | infer mean / p95 ms | top1 | top3 | NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform_legal` (ref) | – | – | 0.00 | 0.10 / 0.11 | 0.000 | 0.087 | 4.759 |
| `listnet_hero_id` | 10.44 | 25.15 | 35.64 | 2.41 / 3.43 | 0.113 | 0.150 | 4.722 |
| `masked_bc` | 9.93 | 17.92 | 27.88 | 2.63 / 4.18 | 0.100 | 0.113 | 4.400 |
| `behavior_transformer` (K=4) | 9.99 | 38.59 | 48.62 | 3.67 / 4.91 | 0.100 | 0.150 | 4.719 |

All well inside the <2 min CPU-light fit budget (worst arm 48.6 s including
reconstruction). A separate K sweep measured 54.5–57.0 s first-call for K=2/4/8
under a busier machine; K=2/4/8, invalid K=6 correctly rejected.

Contract checks over all 80 x 3 scored decisions: max illegal mass `0.0`, max
`|sum(legal)-1|` <= `4.4e-16`, min legal mass >= `1.05e-3`. Determinism: fresh
context, same seed -> bitwise identical probability vectors (checked for all
three scorers with the original schedule and re-checked for `listnet_hero_id`
with the final schedule). Synthetic/no-builder fallback returns legal-normalised
vectors with the fallback flag set.

Note the controlled pair's honest result: pointwise `masked_bc` attains the
lower NLL (4.400 vs 4.722) but the lower top-3 (0.113 vs 0.150) — its sigmoid
objective produces sharper but worse-ranking probabilities (post-softmax by the
shared harness helper). This is an instrument observation on 80 decisions, not
a scientific conclusion.

## Honest caveats

* **None of these is the deployed selector.** `SelectorAssist`, `SeqBlendRuntime`,
  v9 ensemble and frozen selector checkpoints, capability/91m/player auxiliary
  assets and the temperature fit are all absent. Their Top-1/3/NLL numbers are
  **not comparable** to the reported deployed-selector Top-3 range (~0.35–0.50)
  or to any online serving result. All three are flagged `surrogate=False` only
  because that is the required registration flag; their descriptions/caveats
  state plainly that they are research surrogates.
* **Offline label reconstruction.** The corpus stores final pick/ban *sets*,
  not timestamps. Labels are slot `k` of the project's `build_sequence` order,
  the same convention as `TaskBuilder`; they are not timestamped human actions.
  This caveat applies equally to all three scorers and to the existing
  `coach_imitation_surrogate`, and must be held constant in any comparison.
* **Residual leakage risk.** Reconstructing the label at step `k` uses the
  game's final set, which is only known after that (past, training) game ends;
  that is unavoidable offline reconstruction bias, not a future-game leak. The
  evaluation label carries the same bias. Whole-corpus table meta rates are
  excluded from inputs, but the hero action space itself and the reconstruction
  template are corpus-derived. A model is fitted once per context; long runs
  with drifting meta keep a stale model (no online updates).
* **Limited signal.** Context is 18 coarse scalars and the hero is just an ID
  embedding; 800 games / 6k decisions is small for 133 hero embeddings. Absolute
  metrics are weak (top-3 ~0.15 vs 0.087 uniform on this probe) underfit the
  real coach policy. No positive performance claim is made; this is a measuring
  instrument / pipeline check.
* **`behavior_transformer` is not part of the controlled pair.** It changes both
  architecture and objective, uses a straight-through hard cluster selection,
  and its prototype modes are only identifiable up to permutation; K is a
  configuration knob, not a validated choice.
* `masked_bc` is ranked by re-softmaxing sigmoid-trained logits through the
  shared `legal_probs`; this is a deliberate, identical post-processing choice
  for both controlled arms, but it is not the same as optimising the softmax
  likelihood directly.
* The runner's manifest `negative_results.proxies_explicitly_labelled` still
  lists only the pre-existing surrogates until the integrator updates it (out of
  scope here), so these three will appear with `surrogate=False` in reports.
* No output files are written by the module; all fitted state lives only on the
  in-memory `AlgorithmContext`.
