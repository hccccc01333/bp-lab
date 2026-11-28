# S10 — Real game-7 blind-pick batch benchmark (2026-11 archive)

> Preregistration: [`docs/prereg_s10_blind_g7_real.md`](prereg_s10_blind_g7_real.md).
> This note reports a **descriptive, n=6 mechanism check only**. No significance
> test, confidence interval, win-rate estimate, decision-quality or deployment
> claim is made. Measured on Windows / Python 3.12.10 / NumPy 2.5.3 /
> pandas 3.0.6, CPU only, 2026-11-20.

## 1. Write scope and files

Only the four authorized paths were created; no existing file was modified by
this task (the working tree already contained unrelated uncommitted changes,
including concurrent work by other agents).

| path | content |
|---|---|
| `scripts/build_blind_real_tasks.py` | builds the 6 batch tasks + `blind_real_tasks.json` |
| `scripts/analyze_blind_real.py` | runs 4 scorers, checks legality, prints/writes metrics |
| `docs/bench_s10_blind.md` | this report |
| `reports/bench_blind_real/blind_real_tasks.json` | task provenance, targets, used pools, legal hero lists |
| `reports/bench_blind_real/blind_real_metrics.json` | full per-batch/per-algorithm metrics, summary, verification |
| `reports/bench_blind_real/blind_real_metrics.csv` | flat 24-row (6 batch × 4 algorithm) metric table |

Reproduce (no bytecode written, no files outside the four paths):

```powershell
cd .
python -B scripts/build_blind_real_tasks.py
python -B scripts/analyze_blind_real.py
```

Both scripts insert `src/` on `sys.path` and set `sys.dont_write_bytecode=True`;
`ALGORITHMS` and `LOG_FLOOR` are constants at the top of `analyze_blind_real.py`.

## 2. Data and task construction

Sources (read-only):
`<external-winrate-project>/data\history\20260004\matches\{2026110101,2026110501,2026110801}.json`.

For each match, the single `battle_seq=7` record with `len(bp_list) != 20`
(g7 partial BP lists of length 5, 6, 9) supplies the targets from
`battle_player_list`; the partial `bp_list` is **not** used as ordered labels.
Prior battles 1–6 supply the used pool, keyed by **team_id** because camps swap
sides between games; each team has exactly 30 used heroes (6 games × 5).
Legal set = all 133 `HeroTable` ids minus that team's 30 used heroes → 103 legal
actions per batch. Targets are a set; within-batch order is ignored. Camps are
labelled blue/red solely as a naming device under simultaneity; each task is a
fresh `BlindPickState` at step 0 with no own or opponent picks. Opponent picks are
**not modelled** (mirrors allowed, opponent observation hidden).

Algorithms (`algos.run_algorithm` on the same task/mask):
`blind_g7_batch` (registered by importing `kplbp.bench.algo_series_dp`),
`recent_window_prior` (60-day, strictly before each match date, via
`TaskBuilder.frequency_cube`), `meta_prior`, `uniform_legal`.

Batch metrics (prereg): top-5 recall `|top5(p) ∩ T|/5`, top-10 recall
`|top10(p) ∩ T|/5`, mean target probability `(1/5)Σp[h]`, and NLL
`-(1/5)Σ log p[h]`. Every scorer assigns exactly zero mass outside the legal
set, so an out-of-support target contributes `p=0`:

* `nll_all5*` = `-(1/5)Σ log(max(p[h], 1e-12))`: an explicitly **floored
  diagnostic**, not a proper likelihood;
* `nll_legal` = `-(1/|T_legal|)Σ log p[h]` over reachable targets only
  (`n/a` when none exist); 5 of 6 batches have legal targets.

## 3. Structural ceiling — read before the numbers

Actual 巅峰对决 permits cross-game hero reuse, so the prereg legal rule makes
**23 of 30 target-hero instances unreachable**. Legal targets per batch:
1, 1, 1, 2, 0, 2. The mean maximum achievable top-5 recall is therefore
**7/30 = 0.2333** for *every* algorithm; batch 5 (`2026110801` camp 1) has
ceiling 0. The 0/0.2/0.4 recall values below mostly reflect whether a legal
target existed, not prediction skill.

| batch | match / camp (team) | g7 targets | used heroes | legal targets | top-5 ceiling |
|---|---|---|---|---|---|
| 1 | 2026110101 c1 (10031) | 312, 519, 525, 537, 581 | 30 | 1 (525) | 0.200 |
| 2 | 2026110101 c2 (10005) | 312, 519, 525, 537, 581 | 30 | 1 (525) | 0.200 |
| 3 | 2026110501 c1 (10031) | 312, 519, 525, 537, 581 | 30 | 1 (581) | 0.200 |
| 4 | 2026110501 c2 (10002) | 312, 503, 519, 525, 581 | 30 | 2 (525, 581) | 0.400 |
| 5 | 2026110801 c1 (10017) | 126, 128, 142, 175, 519 | 30 | 0 | 0.000 |
| 6 | 2026110801 c2 (10003) | 312, 519, 525, 537, 581 | 30 | 2 (519, 525) | 0.400 |

## 4. Per-batch results

`top5/top10` are recall over all five targets; `hits5` lists target ids actually
placed in the top 5. Full arrays (top-10 ids, `blind_g7_batch` beam lineup and
synergy) are in `blind_real_metrics.json`.

| batch | algorithm | top5 | top10 | mean p | nll_all5* | nll_legal | hits5 |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | blind_g7_batch | 0.000 | 0.200 | 0.001508 | 23.0823 | 4.8877 | – |
| 1 | recent_window_prior | 0.000 | 0.200 | 0.009167 | 22.7214 | 3.0827 | – |
| 1 | meta_prior | 0.200 | 0.200 | 0.003093 | 22.9387 | 4.1693 | 525 |
| 1 | uniform_legal | 0.000 | 0.000 | 0.001942 | 23.0318 | 4.6347 | – |
| 2 | blind_g7_batch | 0.000 | 0.200 | 0.001539 | 23.0783 | 4.8673 | – |
| 2 | recent_window_prior | 0.000 | 0.200 | 0.008665 | 22.7326 | 3.1390 | – |
| 2 | meta_prior | 0.200 | 0.200 | 0.003080 | 22.9395 | 4.1734 | 525 |
| 2 | uniform_legal | 0.000 | 0.000 | 0.001942 | 23.0318 | 4.6347 | – |
| 3 | blind_g7_batch | 0.000 | 0.000 | 0.000481 | 23.3110 | 6.0309 | – |
| 3 | recent_window_prior | 0.000 | 0.000 | 0.002205 | 23.0063 | 4.5076 | – |
| 3 | meta_prior | 0.000 | 0.000 | 0.001968 | 23.0290 | 4.6211 | – |
| 3 | uniform_legal | 0.000 | 0.000 | 0.001942 | 23.0318 | 4.6347 | – |
| 4 | blind_g7_batch | 0.200 | 0.200 | 0.020144 | 18.2358 | 4.1431 | 525 |
| 4 | recent_window_prior | 0.000 | 0.200 | 0.009994 | 18.1592 | 3.9514 | – |
| 4 | meta_prior | 0.200 | 0.200 | 0.005016 | 18.3413 | 4.4068 | 525 |
| 4 | uniform_legal | 0.000 | 0.000 | 0.003883 | 18.4325 | 4.6347 | – |
| 5 | blind_g7_batch | 0.000 | 0.000 | 0.000000 | 27.6310 | n/a | – |
| 5 | recent_window_prior | 0.000 | 0.000 | 0.000000 | 27.6310 | n/a | – |
| 5 | meta_prior | 0.000 | 0.000 | 0.000000 | 27.6310 | n/a | – |
| 5 | uniform_legal | 0.000 | 0.000 | 0.000000 | 27.6310 | n/a | – |
| 6 | blind_g7_batch | 0.200 | 0.200 | 0.020796 | 18.1159 | 3.8432 | 525 |
| 6 | recent_window_prior | 0.200 | 0.400 | 0.022948 | 17.7415 | 2.9073 | 519 |
| 6 | meta_prior | 0.200 | 0.200 | 0.005364 | 18.3079 | 4.3231 | 525 |
| 6 | uniform_legal | 0.000 | 0.000 | 0.003883 | 18.4325 | 4.6347 | – |

## 5. Summary (unweighted mean over the 6 batches)

| algorithm | top5 | top10 | mean p | nll_all5* | nll_legal (n batches) | legal-target top5 hit rate |

|---|---:|---:|---:|---:|---:|---:|
| blind_g7_batch | 0.067 | 0.133 | 0.0074 | 22.2424 | 4.7544 (5) | 0.200 |
| recent_window_prior | 0.033 | 0.167 | 0.0088 | 21.9987 | 3.5176 (5) | 0.100 |
| meta_prior | 0.133 | 0.133 | 0.0031 | 22.1979 | 4.3388 (5) | 0.600 |
| uniform_legal | 0.000 | 0.000 | 0.0023 | 22.2652 | 4.6347 (5) | 0.000 |

Exact summary values (JSON): `blind_g7_batch` top5 `0.066667`, top10 `0.133333`,
mean p `0.007411`, nll_all5 `22.242397`, nll_legal `4.754435`;
`recent_window_prior` `0.033333 / 0.166667 / 0.008830 / 21.998673 / 3.517594`;
`meta_prior` `0.133333 / 0.133333 / 0.003087 / 22.197908 / 4.338766`;
`uniform_legal` `0.000000 / 0.000000 / 0.002265 / 22.265220 / 4.634729`.

Prereg judgements, stated literally:

* **H1 (descriptive)**: `blind_g7_batch` mean top-5 recall (0.0667) is **not
  lower** than `recent_window_prior` (0.0333) — direction satisfied. However,
  `meta_prior` (0.1333) is higher than both on this metric; the ordering is not
  consistent across top-5, top-10 and NLL, and n=6 with a 0.2333 ceiling.
* **H2 (honesty)**: no significance claim of any kind. Per-batch detail and
  direction only, as preregistered; the sample is insufficient to adjudicate.
* **H3 (legality)**: verified — see §6.

## 6. Contract verification

| check | result |
|---|---|
| distributions checked | 24 (6 batches × 4 algorithms) |
| illegal mass (hero outside task legal mask) | **0.0** for all 24 |
| max abs normalization error | `4.44e-16` |
| min probability on any legal hero | `1.02e-05` (all legal heroes get positive mass) |
| output shape / legality of `blind_g7_batch` beam fill | checked per task; batch lineup stored in `task.meta` |
| opponent simultaneous picks | **not modelled** (hidden; legal mask is own-team only) |
| targets outside legal support | 23/30 (recall ceiling 7/30) |

No illegal hero appears in any output distribution; all 24 vectors sum to one
over exactly the prereg legal set.

## 7. What these results cannot prove

1. **No significance / winner claim.** Six batches from three matches of one
   event; no CI, p-value, bootstrap or holdout. The H1 direction is a sample
   description, not evidence of superiority.
2. **The primary recall metric is dominated by the legal-set mismatch.** Real
   game 7 permits reuse; the prereg rule excludes 23/30 target instances. A
   perfect oracle restricted to the same legal set could reach only 0.2333 mean
   top-5 recall. Differences of 1–2 hits are single-hero events (hero 525 or
   519), not stable effects.
3. **NLL on all five targets is not a proper likelihood** here: four-fifths of
   target instances can have probability exactly zero. The 1e-12 floor produces
   the reported `nll_all5*`; `nll_legal` conditions on reachability but has a
   different denominator per batch and is undefined for batch 5.
4. **Opponent simultaneous picks are unmodelled.** Both sides may pick the same
   hero; the scorer never sees or predicts the opponent's five heroes. Any
   interaction/composition dependence between the two lineups is absent.
5. **No win-rate or decision-quality claim.** `blind_g7_batch` maximises a
   hand-weighted meta/role synergy proxy (a mechanism test, `surrogate=True`);
   `recent_window_prior` and `meta_prior` are descriptive frequency priors.
   None is a trained value model or the deployed selector. Agreement with the
   archive's final set is imitation of a reconstructed behaviour, not proof of
   good BP decisions.
6. **Labels are a set, not a temporal sequence.** The partial g7 `bp_list`
   cannot fix a within-batch order; order was deliberately ignored. Side labels
   (camp1=blue, camp2=red) are a naming device, not a real first-pick advantage.

## 8. References (local)

* `docs/prereg_s10_blind_g7_real.md` — preregistered data, metrics, criteria.
* `src/kplbp/env/blind.py` — `BlindPickState` legal mask (own picks only, mirrors allowed).
* `src/kplbp/bench/algorithms.py` — registry, `legal_probs`, `recent_window_prior`, `meta_prior`, `uniform_legal`.
* `src/kplbp/bench/algo_series_dp.py` — `blind_g7_batch` beam/synergy scorer and its caveat.
* `src/kplbp/bench/tasks.py` — `TaskBuilder` / `HeroTable` assets, `DecisionTask` contract.
* `docs/bench_p3_series_dp.md` — prior (synthetic-only) blind batch mechanism test.
