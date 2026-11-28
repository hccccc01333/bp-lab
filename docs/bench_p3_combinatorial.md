# P3 combinatorial scorers — implementation and verification notes

**Scope: mechanism test only.** The three scorers below are measuring instruments
for the pre-registered P3 condition tests in
`docs/prereg_p3_combinatorial_opponent.md` (H1 solver, H3 global, H4 integrity).
They are **not** win-rate, strength, value or deployment claims. Every scorer is
registered with `surrogate=True` and a caveat beginning *"MECHANISM TEST ONLY:
proxy coefficients, no credible value model"*. No CUDA, no trained weights, no
external services are used.

## Files and registration

Only two files were created for this task; no existing file was modified
(the working tree contained uncommitted user changes):

- `src/kplbp/bench/algo_combinatorial.py` — the three scorers.
- `docs/bench_p3_combinatorial.md` — this note.

Registration happens at import time via `@register` from
`kplbp.bench.algorithms`. The existing runner imports only its original
algorithm modules and could not be edited under the write scope, so the
integrating runner must import this module once:

```python
import kplbp.bench.algo_combinatorial  # noqa: F401 -- registers 3 scorers
```

Before that import, `registry()` does not contain the three names. After it,
`run_algorithm(name, task, ctx)` works like any other registered scorer.

| scorer name | mechanism | `surrogate` |
|---|---|---|
| `cpsat_lineup` | CP-SAT-style lineup constraint optimization | `True` |
| `bwk_primal_dual` | Bandits-with-Knapsacks primal-dual heuristic | `True` |
| `lazy_submodular_greedy` | Lazy greedy on a monotone-submodular coverage surrogate | `True` |

## Solver used (explicit)

`cpsat_lineup` uses **OR-Tools CP-SAT when `ortools` is importable**; otherwise
it uses **`scipy.optimize.milp` (HiGHS)** with an explicit 0-1 integrality
vector. In this checkout `ortools` is **not installed** (`find_spec('ortools')
is None`) and SciPy 1.18.1 is, so **every measured result below is from
`scipy.optimize.milp (HiGHS)`**. The OR-Tools branch is implemented but was
not executed. The exact string is exported as
`algo_combinatorial.SOLVER_USED` and written to `task.meta['cpsat_solver']` on
every decision. Budgets: `node_limit = ctx.ilp_node_limit` (200 here) and
`time_limit = 0.10 s` per solve; only a *proven-optimal* solution is accepted,
otherwise the deterministic `ctx.greedy_lineup` fallback is used and recorded
in `task.meta['cpsat_status']` / `['cpsat_solver_status']`.

## Controlled comparison with `ilp_lineup`

The coefficient source, excluded-hero logic, objective (`10 × meta_rate`),
selection bonus (`+4.0`) and ban-phase degeneration are identical to
`ilp_lineup`. The same P0 assignment model as
`kplbp.optimizer.optimize_lineup` (one binary per hero × lane, one hero per
lane, at most one lane per hero) is built directly for the alternative solver;
the existing optimizer function is **not** called, so the solver is the only
intended difference.

Empirical check on seed 42, real test split, all 159 pick decisions:
`ilp_lineup` status `optimal` 159/159, and `cpsat_lineup` had the **same top-1
hero on 159/159 and the same top-3 set on 159/159** pick decisions. This is
evidence that the input is shared, not evidence of any solver advantage.

## Mechanisms (transparent inputs)

- **`cpsat_lineup`** — for pick decisions, solve the shared P0 assignment;
  add `+4.0` to the five selected heroes; normalize with `legal_probs`.
  Ban decisions have no lineup model and degenerate to the meta-ban prior,
  exactly as `ilp_lineup` does.
- **`bwk_primal_dual`** — proxy reward `r_h = meta_rate_h`, proxy cost
  `c_h = clip(meta_rate_h, 0.05, 1)`, budget `B = 0.65 × remaining hand slots`.
  Eight deterministic updates of the multiplicative resource price
  `λ ← clip(λ · exp(η (spend/B − 1)), 1e-3, 1e3)` with `η = 0.5`; the slate is
  the top-`slots` legal heroes by `r − λc` (index tie-break). Final scores
  `r − λc + 1e-3 r`. No RNG. `λ`, budget, spend and slate are recorded in
  `task.meta['bwk_*']`.
- **`lazy_submodular_greedy`** — coverage atoms = one per hero role + three
  meta-rate bands + one global atom. `f(S) = Σ_m w_m (1 − Π_{h∈S}(1−P[h,m]))
  + 0.25 Σ_{h∈S} meta_rate_h` is monotone submodular by construction. A
  Minoux-style lazy heap reuses stale marginal upper bounds and recomputes a
  marginal only when its element reaches the heap top; five selections at
  most. Selected heroes get `+4.0 + 0.05·(rank bonus)`, all legal heroes get
  `0.5 × final marginal`, then `legal_probs`. `task.meta['lazy_*']` records
  the slate, marginals and oracle-call count.

## Verification on real test-split tasks

`TaskBuilder().build(TaskSpec(split='test', sample_limit=300, seed=s))`,
`s ∈ {42, 43}`; `AlgorithmContext` built as in the runner
(`train_cutoff='2026-09-01'`). 133 heroes. For every task and every scorer:
shape `(133,)`, zero mass on all illegal indices, strictly positive mass on
all legal indices, finite values, `|sum(p) − 1| < 1e-8`, and bit-exact equality
with a second call on the same task (determinism).

| seed | tasks (pick/ban) | scorer | mean ms | p50 | p95 | p99 | max | shape/illegal/nonpos/nonfinite/norm violations | nondeterministic |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 300 (159/141) | `cpsat_lineup` | 16.39 | 24.62 | 36.16 | 43.07 | 69.61 | 0/0/0/0/0 | 0 |
| 42 | 300 (159/141) | `bwk_primal_dual` | 1.05 | 0.83 | 2.17 | 4.54 | 14.35 | 0/0/0/0/0 | 0 |
| 42 | 300 (159/141) | `lazy_submodular_greedy` | 4.85 | 4.18 | 8.11 | 12.86 | 22.24 | 0/0/0/0/0 | 0 |
| 43 | 300 (136/164) | `cpsat_lineup` | 13.10 | 0.49 | 32.80 | 38.41 | 44.50 | 0/0/0/0/0 | 0 |
| 43 | 300 (136/164) | `bwk_primal_dual` | 0.89 | 0.78 | 1.68 | 2.46 | 6.04 | 0/0/0/0/0 | 0 |
| 43 | 300 (136/164) | `lazy_submodular_greedy` | 4.39 | 3.98 | 6.63 | 8.61 | 12.31 | 0/0/0/0/0 | 0 |

Maximum observed normalization error was `4.44e-16` (seed 42) and `6.66e-16`
(seed 43). CP-SAT timings include the ban decisions (~0.5 ms, no model);
with a generous 0.25 s budget, the 159 pick decisions on seed 42 solved
optimally with mean 28.58 ms, p95 38.13 ms, p99 46.72 ms, max 57.39 ms. With
the shipped 0.10 s budget all pick decisions on both seeds were
`scipy_milp:optimal` (no fallback) in that run; in a later repeat under higher
host load, 158/159 were optimal and 1/159 hit the time limit and used the
deterministic fallback (recorded as `greedy_fallback:ValueError` with the
solver status preserved in `task.meta['cpsat_solver_status']`). The
"<50 ms typical" claim is a p95/p99
claim on this host; individual outliers above 50 ms occurred, and the hard
cap is the stated node/time budget, not 50 ms.

Agreement with the *reconstructed coach action* (seed 42, 300 decisions;
not a win rate and not a human-timestamped action):

| algorithm | top-1 | top-3 | NLL |
|---|---|---|---|
| `uniform_legal` | 0.0033 | 0.0567 | 4.7572 |
| `meta_prior` | 0.0500 | 0.1733 | 4.6052 |
| `recent_window_prior` | 0.1200 | 0.3000 | 3.5503 |
| `ilp_lineup` | 0.0500 | 0.1533 | 5.2818 |
| `cpsat_lineup` | 0.0500 | 0.1533 | 5.2818 |
| `bwk_primal_dual` | 0.0500 | 0.1733 | 4.6958 |
| `lazy_submodular_greedy` | 0.0500 | 0.1167 | 5.5837 |

These numbers are decision-level agreement on the pre-registered sample; no
clustered bootstrap significance test is run in this note (the runner performs
that separately). They are consistent with the preregistered expected failure
of H1 on proxy inputs and do **not** constitute a win-rate result.

## What these results cannot prove

1. **No win-rate, strength or deployment claim.** All metrics are agreement
   with a coach action reconstructed from final pick/ban *sets*, not a
   timestamped human decision and not a series outcome. No credible value
   model or OPE is used (`reports/research_conclusions_202611.md` §5;
   `src/kplbp/search/proxy_value.py` header).
2. **The solver comparison is input-limited.** Both solvers received the same
   descriptive meta-rate coefficients. Identical top-1/top-3 on 159/159 pick
   decisions shows that changing the solver added no information under this
   proxy; it does not prove that constraint optimization is useless with a
   real value model, nor does it prove any general solver ranking.
3. **BwK guarantees do not transfer.** The budget `0.65 × slots` and cost
   `clip(meta_rate, 0.05, 1)` are transparent proxy constraints, not real BP
   resource limits; rewards are assumed stationary while opponents adapt;
   `T = 3–7` games is far below the bandit asymptotic regime. No regret bound
   is claimed.
4. **Submodularity is a property of the surrogate only.** `f(S)` is submodular
   by construction (coverage + modular), so `1−1/e` applies to that function
   alone. Real KPL synergy is often supermodular (complementary), which
   breaks the guarantee. "Cheap lower bound" names the mechanism's role in
   the comparison; it is **not** a provable bound on the ILP/CP-SAT objective
   or on win probability.
5. **Limited execution coverage.** Only the SciPy/HiGHS solver path was
   verified (ORTools is not installed). Only two seeds × 300 sampled test
   decisions on one Windows host were checked; timing is host-load sensitive.
   Synthetic tables without lane archetypes trigger the greedy fallback and
   were not part of the real-split verification. Registration requires an
   explicit import by the integrating runner, which was outside the write
   scope.
6. **No cross-file changes.** This note and the scorer module are the only
   created files; uncommitted user changes elsewhere were left untouched.
