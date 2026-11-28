# Bench P1: reduced-game equilibrium / regret scorers

> Files created (strict write scope, no existing file modified):
> `src/kplbp/bench/algo_gametheory.py` and this document.
>
> Status: **mechanism test only**. This note reports what was built, the exact
> proxy payoff, measured runtime and measured reduced-game exploitability. It
> does **not** report evidence of stronger ban/pick decision-making.

## 1. Registered scorers

Registered via `@register(...)` from `kplbp.bench.algorithms`, each with
signature `(task: DecisionTask, ctx: AlgorithmContext) -> np.ndarray`,
`surrogate=True`, and a `caveats` string starting with "MECHANISM TEST ONLY":

| name | update rule | returned strategy |
|---|---|---|
| `rm_plus_reduced` | regret matching+ on counterfactual regrets, `R <- max(0, R + r)`, both players every iteration | current (last-iteration) strategy |
| `cfr_plus_reduced` | same RM+ update but players updated on alternating iterations | reach-weighted average strategy |
| `dcfr_reduced` | `R <- R*d_pos + r` if `R>0` else `R*d_neg + r`; `d_pos=t^1.5/(t^1.5+1)`, `d_neg=t^0/(t^0+1)=1/2`; average discount `(t/(t+1))^2` | discounted average strategy |
| `qre_logit` | logit fixed point `sigma_i(a|I) = softmax(lambda * Q_i(I,a))`, 8 iterations | converged logit profile |

All four map the reduced strategy back through a 5% prior floor (mass for legal
heroes outside the reduced pool) and then through the registry's
`legal_probs`, so the output has **exactly zero mass on illegal heroes** and
**strictly positive mass summing to one on every legal hero**.

### Configuration

`GameTheoryConfig` defaults: `K=10`, `horizon=4` plies, `iterations=12`,
`floor_mass=0.05`, DCFR `(alpha=1.5, beta=0, gamma=2)`, `qre_steps=8`,
`br_steps=3`. Override per run with `ctx.gt_config` (dataclass or dict);
`K` is clamped to `[2,10]`, horizon to `[2,6]`, iterations to `[8,120]`.
Verified override: `{"K":6, "horizon":2, "iterations":8}` produced
`K=6, H=2, n_infosets=5`, sum 1.0, illegal mass 0.0 (so the abstraction is
genuinely configurable and CPU stays bounded).

### Registration / integration note

The decorators execute **on import**. The existing `bench/runner.py` imports
only `kplbp.bench.algorithms`; since the write scope forbids editing it, the
integrating agent must add one import line, e.g.
`import kplbp.bench.algo_gametheory  # noqa: F401`, for these names to appear
in `algos.registry()` in a benchmark run. Verification below imported the
module explicitly and called `run_algorithm`, confirming registration.

## 2. Reduced game and payoff construction

**Reduced hero pool.** Top `K` heroes by `meta_pick_rate` (pick) or
`meta_ban_rate` (ban), with a tiny `log1p(frequency)` tie-break from
`ctx.window_counts` (strictly pre-as-of). Cached on `ctx`.

**Tree.** Alternating hero draft of `horizon=4` plies over the reduced pool:
`10*9*8*7 = 5040` leaves, 5861 nodes total. An information set is
`(acting player, ply, own chosen hero identities, sorted ROLES of opponent's
chosen heroes)`. Opponent hero *identity* is hidden, only role is observed, so
this is a genuine imperfect-information abstraction with 185 information sets
-- not a perfect-information tree. Structure is cached on `ctx`.

**Payoff (transparent proxy, not a value model).** For each leaf the acting
side's utility is

```
u_0 = 2 * p_blue - 1
p_blue = sigmoid( 3*(strength_blue - strength_red) + 0.08*(score_blue - score_red) )
strength_side = mean(meta_pick_rate of that side's reduced+base lineup), default 0.35 if empty
```

This is algebraically identical to
`AlgorithmContext.proxy_game_win`, evaluated in closed form over the cached
leaf index lists (calling the helper once per leaf would rebuild a 100-entry
dict 5040 times). The base lineup is the acting state's actual picks; the
score difference is the current series score. **No learned win model is
used.** The project's best per-game signal is test AUC ~0.61, the value track
is NO-GO, and `src/kplbp/search/proxy_value.py` states its proxy is not
credible (`docs/bp_math_foundations.md` §§1.4, 4.3, 7;
`docs/survey_2021_2026/08_game_math.md`).

**QRE lambda.** Fitted lazily once per `ctx` by grid MLE over `lambda in
0.1..8.0` on the *train split only* (`date < ctx.train_cutoff`), using the
smoothed conditional-frequency table from `ctx._ensure_imitation` and the
logged coach actions it counts. It is a behaviour log-likelihood (imitation),
not a win-quality estimate; the fit is in-sample on the smoothed train table.
Measured fitted value on the real corpus: `lambda = 1.0`. Synthetic contexts
(no builder) use the documented fallback `lambda = 1.0`.

## 3. Exploitability / best response

Every solve computes, in the same abstract game:

* `task.meta["gt_exploitability"]` = mean of the two players' best-response gains;
* `task.meta["gt_br_gain_p0"]`, `gt_br_gain_p1` = per-player gains;
* `gt_n_infosets`, `gt_K`, `gt_horizon`, `gt_iterations`, `gt_payoff`, `gt_mode`,
  and `gt_qre_lambda` for QRE.

Best response is computed at the same information sets (the responder may not
condition on hidden opponent identities) by counterfactual action values with
3 inner iterations. These are exploitability numbers **of the proxy game**, not
of KPL BP. Example measured values (real tasks, seed 3, `test` split, K=10,
H=4, 12 iterations):

| scorer | exploitability | BR gain p0 | BR gain p1 |
|---|---:|---:|---:|
| `rm_plus_reduced` | 0.0000 | 0.0000 | 0.0000 |
| `cfr_plus_reduced` | 0.0639 | 0.0488 | 0.0789 |
| `dcfr_reduced` | 0.0036 | 0.0021 | 0.0052 |
| `qre_logit` | 0.1358 | 0.0800 | 0.1916 |

The near-zero RM+/DCFR numbers reflect a nearly flat proxy payoff (all top-K
heroes have close meta rates); they are not evidence that the real draft game
is easy. The larger QRE gap is the expected consequence of bounded rationality
at `lambda=1.0` plus a short fixed-point run.

## 4. Verification and measured runtime

Verification used the project's real corpus (`TaskBuilder`, `split=test`,
`bo=0`, `ban_count=0`, `sample_limit=15`, seed 3) and the project's synthetic
builder (`n_heroes=100`), calling `kplbp.bench.algorithms.run_algorithm` for
each scorer on each task. Checks performed per decision:

* shape `(n_heroes,)`;
* `p[illegal] == 0` exactly;
* `p[legal] > 0` strictly;
* `abs(p.sum() - 1) < 1e-8`;
* `gt_exploitability` finite; identical output on repeated calls (determinism);
* both `ban` and `pick` phases exercised.

Measured end-to-end per-decision latency (Windows, CPU, `K=10`, `H=4`, one
warm context; values in ms):

| scorer | first decision | steady mean | steady p95 |
|---|---:|---:|---:|
| `rm_plus_reduced` | 2539 | 809 | 1002 |
| `cfr_plus_reduced` | 428 | 462 | 595 |
| `dcfr_reduced` | 788 | 827 | 1242 |
| `qre_logit` | 4766 | 731 | 891 |

Steady-state typical cost is under 1 s/decision; p95 occasionally exceeds 1 s
under concurrent load. The first-decision cost is one-time context warm-up
(frequency cube, train-split imitation table, reduced tree, QRE lambda), cached
on `ctx` thereafter. No `100^20` tree is built anywhere: the public tree has
5861 nodes and is built once per `(reduced pool, horizon)`. Earlier under a
different load pattern a 25-decision run gave steady means 530/535/837/688 ms
for the same four scorers; the table above is the most recent measurement.

## 5. What these results CANNOT prove

This is a **mechanism test**, not evidence of stronger BP:

1. The payoff is a meta-rate lineup-strength proxy. It is not a credible
   win-probability model (best reported AUC ~0.61; value track NO-GO). No
   CoJR/regret guarantee transfers to real win outcomes.
2. Regret bounds (`O(1/sqrt(T))` exploitability in two-player zero-sum games)
   hold only for this misspecified 10-hero, 4-ply, role-abstraction game with
   a synthetic zero-sum payoff. Low `gt_exploitability` says the players play
   the *proxy* game well, not that the draft decision is good.
3. `qre_logit`'s lambda is a fitted behaviour likelihood on train coach
   actions. High coach agreement would measure imitation of `pi_b`, not win
   quality; QRE is not Nash and can absorb the same bias as earlier failed
   feature engineering.
4. The full KPL game has ~100 heroes, ~20 sequential hands, hidden intent,
   fear sets, sandbagging, live adaptation and chance nodes. None of that is
   modelled here. The real public tree is `~100!/80!` (~1e39) nodes; this
   abstraction deliberately does not approximate its solution.
5. These scorers are not the deployed selector and do not use the real
   `SelectorAssist` runtime. They cannot establish "better than coach"
   without a credible counterfactual evaluator; the project's OPE has
   effective sample size 1-2/165 and is structurally unusable.
6. Runtime numbers are from a specific loaded machine; they demonstrate CPU
   boundedness of the abstraction, not production latency guarantees.

The honest reading: these four scorers let the benchmark compare *how equilibrium
and bounded-rationality solution concepts behave under a transparent proxy*,
with exploitability reported rather than hidden. They cannot turn a weak value
model into a stronger BP agent.
