# P1 low-budget search scorers in the unified BP benchmark

> Scope: this note documents **two files only** —
> `src/kplbp/bench/algo_search.py` (implementation) and this file. Nothing else
> was changed; the working tree's pre-existing uncommitted changes were left
> untouched.

## 0. What this is, and what it is not

This adds three legal-action scorers to the benchmark registry as
**mechanism / condition tests**. It is **not** a win-rate study, not a strength
claim, and not a deployment ingredient.

The leaf evaluator is `src/kplbp/search/proxy_value.py :: ProxyValue`. Its own
header states that the value-credibility gate FAILED
(`reports/value_credibility_a.md`), so every value below is a *proxy objective*.
The class deliberately ships two different weight sets:

* `V_SEARCH` — drives the search / lookahead;
* `V_AUDIT` — independent leaf judge, so the search does not grade its own
  homework.

All three scorers are registered with `surrogate=True` and an explicit caveat
string. All three end in `legal_probs(...)`: exactly zero mass on illegal
heroes, strictly positive normalized mass on every legal hero.

These scorers answer only questions of the form: *"does this search mechanism
run at 8/32/128 sims on CPU, how does it reshape a distribution relative to a
same-budget greedy/reference policy, and what are its pathologies?"* They
cannot answer "is this a better ban/pick decision" (§5).

## 1. Registration and how to invoke

Import the module **before** asking the registry for algorithms:

```python
import kplbp.bench.algo_search  # noqa: F401 — registers three scorers
from kplbp.bench import algorithms as algos
from kplbp.bench.tasks import TaskBuilder, TaskSpec

built = TaskBuilder().build(TaskSpec(name="p1", split="test", sample_limit=200))
ctx = algos.AlgorithmContext(table=built.table, hero_ids=built.hero_ids,
                             builder=None)
p = algos.run_algorithm("pimc_determinization", built.tasks[0], ctx)
```

The benchmark runner (`src/kplbp/bench/runner.py`) reads `algos.registry()` but
does **not** import this module; existing files were out of write scope for
this task, so the import must be performed by the calling script (e.g. a
small wrapper that imports `algo_search` and then calls `runner.main(...)`).
Without that import the three names are absent from the registry — this is a
deliberate, documented consequence of the strict write scope, not a bug.

### Sim budget

Resolution order: `ctx.search_sim_budget` > env var `KPLBP_SEARCH_SIMS` >
default **32**. Requested integers snap to the nearest supported budget in
`{8, 32, 128}` so runtime stays bounded; the request, source and effective
budget are written to `task.meta` (`p1_search_sim_requested`,
`p1_search_sim_source`, `p1_search_sims`) for the manifest. Verified:
env `128` → 128, env `7` → 8. `one_step_rosmo` consumes **0** sims (one proxy
evaluation per legal action).

## 2. Mechanisms

Shared ingredients (all read-only reuse, no new assets):

* behaviour/policy prior `pi_b`: `sqrt(freq_count + 1) * (0.05 + meta_rate)`
  over legal heroes; `freq_count` comes from `ctx.window_counts(...)`, which is
  strictly before `as_of_date` (no same-day leakage); meta rates from
  `ctx.table`.
* public state: own picks always; opponent picks only when the task is
  `info_mode="full"` and the state is not `BlindPickState` — otherwise the
  opponent hand is represented solely by determinization samples.
* hidden-hand prior: opponent intended lineups sampled without replacement from
  `pi_b`, with observed opponent picks forced in; deterministic per
  `task.decision_id` (no use of the expert label).
* shallow leaf: greedily fill own lineup to five by `pi_b`, remove the
  candidate from the sampled opponent hand (denial for bans), then score with
  `ProxyValue`. This is **not** minimax and the opponent never adapts.

### `pimc_determinization` (8/32/128 sims)

For each sampled hidden hand, `V_SEARCH` solves the shallow perfect-info
subproblem (argmax over the top-16 prior-ranked legal actions); `V_AUDIT`
independently judges the winning leaf and modulates that sample's vote weight
(`1/(1+exp(-audit))`). Votes are accumulated and passed through `legal_probs`.

**Strategy-fusion caveat.** Determinization treats the sampled opponent system
as fixed while our action is chosen. A real opponent that reacts to our pick
violates this independence assumption; the vote can then be systematically
wrong no matter how many determinizations are drawn (Ginsberg 2001; Lisy 2014
— see `docs/survey_2021_2026/04_planning.md` rows 2/7 and its negative-result
notes). The hidden prior is itself uncalibrated (intent accuracy 20–26%,
`docs/bp_math_foundations.md` §1.3), so votes inherit prior mis-specification.
At small budgets the vote is winner-take-all and the output is very peaked —
this is a mechanism artifact, not confidence.

### `gumbel_mcts_lite` (8/32/128 sims)

Pure NumPy (no JAX mctx, no torch). At the node: top-16 legal actions by
`pi_b`; sequential halving over `ceil(log2(K))` rounds, each round spending a
constant number of perturbed `V_SEARCH` leaf evaluations per surviving action;
elimination rank = mean Q + `log pi_b` + Gumbel noise. The surviving actions
get an independent `V_AUDIT` leaf judgment before `legal_probs`.

This is a **depth-1 tree** (root node only) — explicitly "lite", not a full
MCTS. The Gumbel policy-improvement guarantee requires accurate Q and full
prior support; a failed-credibility proxy and a frequency prior provide
neither, so **the guarantee does not transfer**. With few sims the halving is
intentionally noise-dominated. See
`docs/survey_2021_2026/04_planning.md` row 13.

### `one_step_rosmo` (0 sims)

Closed form of
`max_pi [<pi, A> - lambda * KL(pi || pi_b)]`:
`pi(a) ∝ pi_b(a) * exp(A_a / lambda)`, where `A_a` is a single-step `V_AUDIT`
leaf-value advantage (centered over legal actions) and `lambda` defaults to
`max(0.1, std(A))` (override with `KPLBP_ROSMO_LAMBDA`). This is the regularized
one-step offline improvement idea of arXiv:2210.05980 (Liu et al., ICLR 2023),
which reported 5.6% wall-clock / +43% score *in Atari*. Those numbers are not
evidence for this proxy, for KPL BP, or for real win rate; they only motivated
choosing a CPU-cheap one-step variant over full MuZero-Unplugged search.

### Diagnostic baseline (not registered)

`greedy_same_budget(task, ctx, budget=None)` is an **unregistered** diagnostic:
same number of proxy evaluations and same hidden samples as the search
scorers, but it averages `V_SEARCH` leaf values and takes the argmax (no vote,
Gumbel or regularizer). Compare against it, never against a zero-compute
baseline. It is not part of the runner's algorithm list.

## 3. Verification performed (2026-11-20, Windows, Python 3.12, CPU)

* **Import/registry**: `kplbp.bench.algo_search` imports cleanly; all three
  names appear in `algos.registry()` with `surrogate=True` and non-empty
  caveats.
* **Real tasks**: `TaskBuilder().build(TaskSpec(split="test", sample_limit=6,
  seed=7))` produced 133-hero tasks; each scorer was run on real decisions.
* **Contract**: for every scorer and every tested task — output shape
  `(n_heroes,)`, `p[illegal] == 0`, `p[legal] > 0`, `sum(p) == 1` to 1e-10.
  Also checked on synthetic 100-hero tasks, on 20 synthetic `BlindPickState`
  tasks, and on a real task with `info_mode="opponent_picks_hidden"`.
* **Budget sweep** (3 real tasks, mean ms/decision after one-time asset load;
  `KPLBP_SEARCH_SIMS` / ctx attribute):

| budget | pimc | gumbel | one_step_rosmo | greedy_same_budget |
|---|---|---|---|---|
| 8 | 46.7 | 15.7 | 46.0 | 61.8 |
| 32 | 216.9 | 17.0 | 35.2 | 157.1 |
| 128 | 618.4 | 53.5 | 36.3 | 806.4 |

  Max observed at 128 sims: PIMC 696 ms, greedy 905 ms. All well under the
  2 s/decision target on this 4c-class CPU. One-time `ProxyValue()` asset load
  measured 1.626 s and the frequency-cube build is part of task construction;
  both are outside the per-decision numbers above.
* **Mechanism diagnostics on 6 real test tasks** (seed 7, `sample_limit=6`):

| scorer | top-1 = coach label | KL(scorer‖meta) | entropy (nats) |
|---|---|---|---|
| meta_prior | 0.000 | 0.0000 | 4.750 |
| greedy_same_budget (32) | 0.000 | 0.5349 | 4.042 |
| pimc_determinization (32) | 0.167 | 4.0853 | 0.327 |
| gumbel_mcts_lite (32) | 0.000 | 0.5475 | 4.027 |
| one_step_rosmo (0) | 0.000 | 0.6083 | 3.976 |

  Top-1 agreement with same-budget greedy: PIMC 0.50, Gumbel 1.00, ROSMO 0.50.
  Gumbel collapsing to the greedy top-1 at 32 sims is itself a relevant
  negative/condition result: with a non-credible proxy leaf, the halving adds
  almost no ranking signal. PIMC's near-one-hot output (entropy 0.33) shows the
  small-sample vote pathology. These six decisions have **no statistical
  power**; the table is a pipeline/mechanism smoke check only. "Coach label"
  means imitation of the reconstructed order, not win quality
  (`src/kplbp/bench/tasks.py` header; `docs/bp_math_foundations.md` §6.4).

## 4. What these results CANNOT prove

Stated explicitly, per the honesty requirement:

1. **No win-rate / decision-quality claim.** The proxy failed its credibility
   gate; `V_SEARCH` and `V_AUDIT` are hand-set, non-causal rule weights. A
   better benchmark score would only mean better agreement with a reconstructed
   coach action or a shifted proxy distribution.
2. **No validation of PIMC under adaptation.** Strategy fusion is unaddressed:
   determinizations are static, so any gain/loss says nothing about an opponent
   that responds to our pick. The hidden prior is uncalibrated.
3. **No Gumbel guarantee.** Non-credible Q + truncated prior support + depth-1
   tree + 8–32 sims means the theoretical one-step improvement bound is not
   applicable; the observed Gumbel≈greedy top-1 is consistent with that.
4. **No ROSMO transfer.** arXiv:2210.05980's 5.6%/43% is an Atari result under
   a learned model; here the advantage is one proxy score and the "behavior
   policy" is a frequency/meta prior. Nothing about wall-clock efficiency in
   real KPL BP follows.
5. **No statistical inference from the smoke numbers.** Six to twelve real
   decisions, one seed, one split; no clustered bootstrap, no holdout
   confirmation. Synthetic and blind-pick runs prove only code-path validity.
6. **No search-vs-value endorsement.** `docs/bp_math_foundations.md` §7 and
   `reports/research_conclusions_202611.md` classify value/search as NO-GO;
   this work implements mechanisms for condition testing, it does not reverse
   that gate.

## 5. References (local / cited in the survey)

* `src/kplbp/search/proxy_value.py` — V_SEARCH / V_AUDIT, credibility warning.
* `docs/survey_2021_2026/04_planning.md` — PIMC, Gumbel MCTS, MuZero
  Unplugged/ROSMO, negative results 1–3, sim-budget消融 checklist.
* `docs/bp_math_foundations.md` §§1.3–1.4, 2, 7 — hidden types, proxy objective,
  series DP (not used as value here), why search math is vacuous without a
  credible payoff.
* arXiv:2210.05980 (Liu et al., ICLR 2023) — ROSMO negative-result context.
* Ginsberg 2001 (JAIR 14) / Lisy 2014 (doi:10.14311/ap.2014.54.0333) /
  Cowling et al. 2012 — determinization, strategy fusion and IS-MCTS caveats.
