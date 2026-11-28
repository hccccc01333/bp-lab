# P3 series-state DP and blind G7 batch scorers in the unified BP benchmark

> Scope: this note documents **two files only** —
> `src/kplbp/bench/algo_series_dp.py` (implementation) and this file. Nothing
> else was changed; the working tree's pre-existing uncommitted changes were
> left untouched. No report JSON/CSV, no test file and no source file outside
> those two paths was created or modified.
>
> All numbers below were measured on Windows / Python 3.12.10, NumPy 2.5.3,
> pandas 3.0.6, CPU only (no CUDA), on 2026-11-20. They are pipeline/mechanism
> evidence, not scientific results (§5).

## 0. What this is, and what it is not

This adds two legal-action scorers to the benchmark registry as
**mechanism / condition tests**. Both are registered with `surrogate=True` and
the identical caveat string, whose exact prefix is:

```
MECHANISM TEST ONLY: proxy value, no credible win model
```

The per-game win probability is a transparent meta-rate lineup-strength proxy
(`AlgorithmContext.proxy_game_win`), **not** a trained or credible win model.
The series DP is exact as a recursion; its input is not. The blind batch
objective is a hand-weighted rule of the same family as
`src/kplbp/search/proxy_value.py`'s `V_SEARCH`/`V_AUDIT`, whose credibility gate
failed (`reports/value_credibility_a.md`). Neither scorer supports a win-rate,
decision-quality or deployment claim (§5).

Both scorers end in `legal_probs(...)`: exactly zero mass on illegal heroes,
strictly positive normalized mass on every legal hero.

## 1. Registration and how to invoke

Import the module **before** asking the registry for algorithms:

```python
import kplbp.bench.algo_series_dp  # noqa: F401 — registers two scorers
from kplbp.bench import algorithms as algos
from kplbp.bench.tasks import TaskBuilder, TaskSpec

built = TaskBuilder().build(TaskSpec(name="p3", split="test", sample_limit=60))
ctx = algos.AlgorithmContext(table=built.table, hero_ids=built.hero_ids, builder=None)
p = algos.run_algorithm("series_dp_full", built.tasks[0], ctx)
```

The registered names are:

| name | surrogate | reused_asset | mode flag in `task.meta` |
|---|---|---|---|
| `series_dp_full` | `True` | `series_value.py :: series_win_prob / game_marginal` + `algorithms.py :: proxy_game_win` | `series_dp_full_mode="state_recursion"`, `series_dp_full_n_future_games=<int>` |
| `blind_g7_batch` | `True` | none (self-contained rule; cf. `proxy_value.py :: V_SEARCH`) | `blind_g7_batch_applied`, `blind_g7_batch_mode`, plus batch details (§4) |

The benchmark runner (`src/kplbp/bench/runner.py`) reads `algos.registry()` but
does **not** import this module (existing files were out of write scope).
Without the explicit import the two names are absent from the registry — a
deliberate, documented consequence of the strict write scope, not a bug.
The unregistered diagnostic `series_dp_flat_future(task, ctx)` is exposed for
the controlled-comparison check (§3) and is not in the registry.

## 2. Series DP recurrence (exact), value input (proxy)

Let $n=\mathrm{bo}/2+1$, score $z=(a,b)$, and $p_j$ the blue-win probability of
the $j$-th remaining game. The recurrence in `env/series_value.py:31-57` is

$$
V(a,b)=p_{a+b}\,V(a+1,b)+(1-p_{a+b})\,V(a,b+1),\qquad
V(n,b)=1,\quad V(a,n)=0,
$$

and needs $n_{\rm ps}=(n-a)+(n-b)-1$ probabilities. The marginal of winning the
next game is
$m(z;p)=V(z+e_A;p)-V(z;p)$ (`game_marginal`, `series_value.py:71-76`).

### 2.1 State-dependent future probabilities (the new part)

For each remaining game the two teams greedily take their five highest-meta
heroes that are still **available**. Availability excludes:

* the series-wide global-BP used pool `state.used(side)` (prior games *and*
  picks already made in the current game) when `fearless=True` — exactly the
  pool that produces the cross-game ban/pick restriction
  (`env/draft.py:332-355`, `docs/bp_math_foundations.md` §1.1); and
* heroes consumed by earlier modelled future games (each future game uses five
  heroes and removes them), plus the candidate hero of the current action
  (for a pick: removed from our own future pool; for a ban: removed from the
  opponent's future pool).

The two resulting lineups are converted to a per-game blue-win probability by
the **same** proxy as the existing scorer,

$$
p=\sigma\!\Big(3\big(\overline{\text{meta}}(\text{blue})-
\overline{\text{meta}}(\text{red})\big)+0.08(z_{\rm blue}-z_{\rm red})\Big),
$$

where $\sigma$ is the logistic function and $\overline{\text{meta}}$ is the
mean `meta_pick_rate` of a lineup (empty lineup → 0.35). The immediate game's
$p_0$ uses the current partial lineups `own+[candidate]` and `opp`, exactly as
`series_dp_marginal` does. The future vector is

$$
\texttt{ps}_{\rm full}=[\,p_0,\;p_1(z,\text{pool}),\dots,p_{n_{\rm ps}-1}(z,\text{pool})\,],
$$

and the candidate score is

$$
\texttt{score}[h] \;=\; \texttt{base}[h] + 6\cdot\texttt{game\_marginal}
(\texttt{ps}_{\rm full},\,n,\,z) \quad\text{(pick)},
$$

$$
\texttt{score}[h] \;=\; \texttt{base}[h] + 4\max\!\big(0,\,
V(\texttt{ps}^{\text{without }h}_{\rm full},n,z) -
V(\texttt{ps}^{\text{with }h}_{\rm full},n,z)\big)\quad\text{(ban)}.
$$

Simplifications, recorded explicitly: side assignment and the score
difference are held at their current values for future games; only the acting
side's opponent-pick list is used as shown by the state (the existing
`series_dp_marginal` does the same, so the controlled comparison is unaffected).
`_fast_win` is an algebraically identical, precomputed form of
`proxy_game_win` used to stay within the latency budget; measured max
difference over 80 random lineups: **0.0**.

### 2.2 Controlled comparison against `series_dp_marginal`

`series_dp_marginal` (`bench/algorithms.py:364-405`) uses the same base
`base+1e-3`, the same proxy function, the same coefficients (6 pick / 4 ban),
and the same `game_marginal`; its future vector is
$\texttt{ps}_{\rm flat}=[p_0,0.5,\dots,0.5]$ — i.e. it ignores the cross-game
used-pool state. **The only intended difference is this DP input vector.**

Proof mechanism: the unregistered `series_dp_flat_future` runs the *same*
scaffolding with `_flat_future_ps` substituted. On every **pick** decision in
the sample, `series_dp_flat_future` reproduces `series_dp_marginal` **exactly**
(max absolute probability difference `0.0` over 31 BO7 picks and 36 BO5 picks).
On bans the control scorer intentionally still uses a series-probability
difference where `series_dp_marginal` uses a raw $p$ difference; that is a
recursion difference too, but the two are not expected to be identical there.

Observed effect of the real recursion: `series_dp_full` and
`series_dp_marginal` produced different distributions on **67/67** sampled
pick decisions; the argmax was unchanged on all 67 in this small sample. This
is a mechanism observation with no statistical power (§5).

## 3. Blind game-7 batch scorer

### 3.1 Formulation

A blind task is detected by `isinstance(state, BlindPickState)` or an explicit
`task.meta["blind"]` flag. The acting side's five simultaneous picks are
optimised as a **batch** from its current partial lineup and the legal pool
(opponent picks are hidden; no bans; mirrors allowed — `env/blind.py:66-87`).

Synergy proxy, for a lineup $L$ of size $k$:

$$
S(L)=0.55\,\overline{\text{meta}}_i
    +0.25\,\frac{|\{\text{roles in }L\}|}{k}
    +0.20\,\frac{1}{\binom{k}{2}}\sum_{i<j}
       \mathbf 1[\text{role}_i\neq\text{role}_j]\sqrt{\text{meta}_i\text{meta}_j}.
$$

A deterministic beam search of width 4 expands each partial lineup by every
legal hero and keeps the top four by $S$ (ties broken by the hero-ID tuple),
for `remaining = 5 - len(own)` slots. The score is updated in O(1) per
expansion from sufficient statistics; the incremental value matches a direct
recomputation of $S$ to `1.11e-16` on all 20 blind tasks.

The chosen batch then tilts the current decision while keeping full legal
support:

$$
\texttt{score}[h]=\log(\texttt{prior}[h])
 +2.5\,\mathbf 1[h\in\texttt{batch}\cap\text{legal}]
 +1.5\,\mathbf 1[h=\texttt{batch}[|\text{own}|]],
\qquad \texttt{out}=\texttt{legal\_probs}(\texttt{score},\texttt{mask}).
$$

Relative to the legal meta prior, the largest per-decision probability change
on the 20 blind tasks averaged **0.522** (max **0.679**) — the batch materially
reshapes the distribution, as intended for a mechanism test. `task.meta` gains
`blind_g7_batch_applied=True`, `blind_g7_batch_mode="batch_synergy"`,
`blind_g7_batch_lineup`, `blind_g7_batch_synergy`,
`blind_g7_batch_remaining_slots`. Audited check: every filled hero (those not
already in `own`) is legal.

### 3.2 Non-blind fallback

Any non-blind task returns `legal_probs(base+1e-3, mask)` with
`blind_g7_batch_applied=False`, `blind_g7_batch_mode="non_blind_prior_fallback"`
and an explicit `blind_g7_batch_reason`. This is a plain legal prior, not a
silent copy of another scorer's value logic.

## 4. Verification performed

Setup: `PYTHONPATH=src`, `python -B` (no bytecode files written), real tasks
from `TaskBuilder().build(...)` on `data/processed/{games,heroes}.parquet`;
synthetic blind tasks from
`build_synthetic_tasks(40, seed=7, n_heroes=100, blind_fraction=0.5,
spec=TaskSpec(blind_game7=True))`.

* **Registry**: both names present, `surrogate=True`, non-empty caveats with
  the exact required prefix.
* **Real tasks**: 60 BO7 decisions + 60 BO5 decisions, 133 heroes. Per scorer
  per decision: output shape `(n_heroes,)`, zero mass on illegal heroes,
  positive mass on every legal hero (min observed legal mass `0.006`), norm
  error ≤ `4.44e-16`. Total 240 scorer/task checks, illegal mass `0`.
* **Synthetic**: 40 tasks (20 blind / 20 non-blind), 100 heroes; all contract
  checks pass; `blind_g7_batch_applied` is `True` on exactly the 20 blind tasks
  and `False` on the other 20; `series_dp_full` also legal/normalized on blind
  states (no `used` method → empty pool).
* **Determinism**: two identical runs on 20 tasks per scorer (real BO7 +
  synthetic) gave **exactly equal** arrays (`np.array_equal`, no tolerance).
* **Latency** (ms/decision, warm; mean / p95 / max):

  | task set (n) | `series_dp_full` | `blind_g7_batch` |
  |---|---|---|
  | BO7 real (60) | 14.78 / 16.90 / 18.76 | 0.08 / 0.12 / 0.19 |
  | default real (60) | 10.04 / 12.04 / 13.31 | 0.09 / 0.14 / 0.26 |
  | synthetic all (40) | 5.43 / 9.17 / 9.59 | 3.69 / 12.16 / 14.25 |
  | synthetic blind only (20) | 2.81 / 3.70 / 4.38 | 12.97 / 24.90 / 32.36 |

  Worst observed decision across all sets: **32.36 ms** (`blind_g7_batch` on a
  synthetic blind step), **18.76 ms** (`series_dp_full` on BO7 real). All
  < 50 ms; no CUDA, no GPU calls, no one-time asset load enters the timed path.

A verification bug found and fixed during this work: an early beam
implementation stored hero *table indices* in the batch, so the batch never
mapped back to legal heroes; the audit now asserts that every filled hero is a
legal hero ID and checks the final synergy against a direct recomputation.

## 5. What these results cannot prove

Stated explicitly, per the honesty requirement:

1. **No win-rate / decision-quality / deployment claim.** The per-game $p$ is
   a transparent meta-rate rule, not a trained value model (best reported
   per-game AUC ≈ 0.60–0.63; `docs/bp_math_foundations.md` §1.4). The exact DP
   only propagates a proxy correctly; it does not validate the proxy. The
   blind synergy weights are hand-set descriptive rules, not causal payoffs.
2. **The controlled comparison isolates a mechanism, not quality.** Matching
   `series_dp_marginal` with flat futures (diff `0.0`) proves that the only
   changed ingredient is the recursion. The resulting distribution differences
   (67/67 picks) say nothing about which scorer decides better in real BP.
3. **No evidence that series-state modelling helps.** The argmax was unchanged
   on all 67 sampled picks; there is no clustered bootstrap, no holdout and no
   credible reward. Agreement with the reconstructed coach is imitation of a
   behaviour policy whose order is itself reconstructed
   (`bench/tasks.py` header; `docs/bp_math_foundations.md` §6.4).
4. **No real game-7 claim.** The offline corpus has no usable 3-3 blind game-7
   records (`bench/tasks.py:432-436`), so all blind tests are synthetic. The
   opponent's simultaneous hidden five are not modelled at all; opponent
   intent/system is latent (`docs/bp_math_foundations.md` §1.3–1.5). The batch
   result proves only that the code path runs and reshapes a distribution.
5. **Unmodelled dynamics.** Future side assignment, score diff, opponent
   counter-bans and adaptation are held fixed; the greedy top-5 future lineup
   is a modelling device, not a forecast. These simplifications are part of
   the mechanism, not findings about KPL series.
6. **No reversal of prior gates.** `docs/bp_math_foundations.md` §7 and
   `reports/research_conclusions_202611.md` classify value/search/OPE as NO-GO;
   this module implements auditable mechanisms for condition testing and does
   not overturn those conclusions.
7. **No portability of the timing numbers.** Latency was measured on one
   Windows machine, warm, on 133- and 100-hero tables and ≤60 decisions; it
   scales roughly linearly in hero count and future-game count and was not
   measured on other hardware or under the full runner's concurrent load.

## 6. References (local)

* `src/kplbp/bench/algo_series_dp.py` — implementation, caveats, meta flags.
* `src/kplbp/bench/algorithms.py:65-112,364-405` — registry, `legal_probs`,
  `proxy_game_win`, `series_dp_marginal` control.
* `src/kplbp/env/series_value.py:31-76` — exact DP, closed form, `game_marginal`.
* `src/kplbp/env/draft.py:332-355` / `src/kplbp/env/blind.py:66-87` — legal masks,
  global-BP used pools, blind game 7.
* `src/kplbp/search/proxy_value.py:1-39,120-136` — V_SEARCH/V_AUDIT and the
  explicit non-credible-proxy warning.
* `docs/bp_math_foundations.md` §§1.1, 1.4, 2, 7; `docs/prereg_p3_combinatorial_opponent.md` §§1, 4.
