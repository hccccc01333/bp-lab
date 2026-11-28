"""CLI runner for the unified KPL BP benchmark.

Example (CPU-only smoke test)::

    python -I scripts/bench_smoke.py --sample 200 --seeds 42

Outputs (never overwrite previous files) are written under ``reports/bench/``:
one structured ``*.json`` (manifest + results + explicit negative-result
fields), one ``*_per_decision.csv`` and one ``*_summary.csv``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from kplbp.bench import PROTOCOL_VERSION
from kplbp.bench import algorithms as algos
from kplbp.bench import metrics, rollout, stats

# P1 algorithm modules register their scorers via @register on import.
# Keep this list explicit so a broken optional module fails loudly rather
# than silently dropping algorithms from the leaderboard.
import kplbp.bench.algo_imitation  # noqa: E402,F401
import kplbp.bench.algo_gametheory  # noqa: E402,F401
import kplbp.bench.algo_search  # noqa: E402,F401
import kplbp.bench.algo_offline_rl  # noqa: E402,F401
import kplbp.bench.algo_policy_rl  # noqa: E402,F401
import kplbp.bench.algo_combinatorial  # noqa: E402,F401
import kplbp.bench.algo_opponent  # noqa: E402,F401
import kplbp.bench.algo_series_dp  # noqa: E402,F401
import kplbp.bench.algo_team_prior  # noqa: E402,F401
import kplbp.bench.algo_sequence_opponent  # noqa: E402,F401
import kplbp.bench.algo_series_adapt  # noqa: E402,F401
import kplbp.bench.algo_btl  # noqa: E402,F401

from kplbp.bench.tasks import (
    DEFAULT_SPLIT_WINDOWS,
    SNAPSHOT_LAG_DAYS,
    BuildResult,
    TaskBuilder,
    TaskSpec,
    build_synthetic_tasks,
)
from kplbp.bench.peak_tasks import PeakTaskBuilder
from kplbp.paths import REPORTS_DIR


DEFAULT_OUT_DIR = REPORTS_DIR / "bench"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Unified KPL Ban/Pick benchmark (CPU only)")
    ap.add_argument("--sample", type=int, default=200, help="maximum decisions per seed")
    ap.add_argument("--max-games", type=int, default=None,
                    help="cap games before building tasks (keeps all hands of included games)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--split", default="test", choices=tuple(DEFAULT_SPLIT_WINDOWS))
    ap.add_argument("--bo", type=int, default=0, help="0=any, or 3/5/7")
    ap.add_argument("--ban-count", type=int, default=0, help="0=any, or 4/5")
    ap.add_argument("--no-global-bp", action="store_true", help="disable series-wide hero pool")
    ap.add_argument("--blind-game7", action="store_true", help="include the game-7 blind-pick condition note")
    ap.add_argument("--info-mode", default="full", choices=("full", "opponent_picks_hidden", "blind"))
    ap.add_argument("--horizon", default="single_hand", choices=("single_hand", "full_series"))
    ap.add_argument("--synthetic", action="store_true", help="use synthetic data for a pipeline check")
    ap.add_argument("--peak", action="store_true",
                    help="T10: build tasks from the ordered peak-rank BP parquet")
    ap.add_argument("--games-path", type=Path, default=None,
                    help="alternative games parquet (e.g. forward corpus with 2026-11 chronological BP)")
    ap.add_argument("--date-from", default=None,
                    help="explicit inclusive window start (robustness folds); overrides --split window")
    ap.add_argument("--date-to", default=None,
                    help="explicit exclusive window end (robustness folds); overrides --split window")
    ap.add_argument("--order-source", default="reconstructed_from_sets",
                    choices=("reconstructed_from_sets", "true_bp_list_forward"),
                    help="provenance of per-hand order; use true_bp_list_forward for 2026-11 archive")
    ap.add_argument("--as-of-date", default=None,
                    help="freeze the prior at this date (forward OOS: 2026-11-01, no future games)")
    ap.add_argument("--train-cutoff", default=None,
                    help="freeze learned models at this date (forward OOS: 2026-09-01)")
    ap.add_argument("--league-id", default=None,
                    help="S8 condition axis: restrict the corpus to one competition id")
    ap.add_argument("--team-id", default=None,
                    help="T05 condition axis: restrict to games where this team played (either side)")
    ap.add_argument("--train-exclude-league-id", default=None,
                    help="T05 LOTO: exclude this league from the training view only")
    ap.add_argument("--phase", default="any", choices=("any", "ban", "pick"),
                    help="HoKDraftBench v0 task filter: ban=T01, pick=T02, any=both")
    ap.add_argument("--algorithms", nargs="+", default=None, help="subset of registered algorithms")
    ap.add_argument("--recent-window-days", type=int, default=60,
                    help="S4 condition axis: length of the recent-window prior")
    ap.add_argument("--train-fraction", type=float, default=1.0,
                    help="S5 condition axis: deterministic fraction of history available to learning algorithms")
    ap.add_argument("--listnet-temperature", type=float, default=1.0,
                    help="S6 DIAGNOSTIC ONLY: oracle temperature on listnet logits (not deployable)")
    ap.add_argument("--n-boot", type=int, default=1000, help="cluster bootstrap resamples")
    ap.add_argument("--ci", type=float, default=0.95)
    ap.add_argument("--baseline", default="uniform_legal")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return ap.parse_args(argv)


def _unique_paths(out_dir: Path) -> dict[str, Path]:
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    token = f"{stamp}_{uuid.uuid4().hex[:8]}"
    paths = {
        "json": out_dir / f"bench_{token}.json",
        "per_decision": out_dir / f"bench_{token}_per_decision.csv",
        "summary": out_dir / f"bench_{token}_summary.csv",
    }
    for key, path in paths.items():
        n = 1
        original = path
        while path.exists():  # defensive: never overwrite an existing report
            path = original.with_name(f"{original.stem}_{n}{original.suffix}")
            n += 1
        paths[key] = path
    return paths


def _negative_results() -> dict[str, Any]:
    """Explicit prior negative results; this harness does not re-derive them."""
    return {
        "claim_scope": "measuring instrument / pipeline check only; no scientific conclusion from smoke runs",
        "prior_findings": {
            "imitation_top3_range": [0.35, 0.50],
            "win_rate_auc_best": 0.61,
            "value_search_ope_positive_evidence": False,
            "trajectory_ips": {"ess_range": [1, 2], "n_decisions": 165, "collapsed": True},
            "source": "reports/research_conclusions_202611.md",
        },
        "this_run_claims_positive_result": False,
        "proxies_explicitly_labelled": [
            "coach_imitation_surrogate (NOT the deploy selector)",
            "series_dp_marginal (DP exact, per-game p is a proxy)",
            "ilp_lineup (descriptive coefficients, no causal value claim)",
            "listnet_hero_id / masked_bc / behavior_transformer (research surrogates, NOT the deploy selector)",
            "rm_plus_reduced / cfr_plus_reduced / dcfr_reduced / qre_logit (MECHANISM TEST ONLY: meta-rate proxy payoff)",
            "pimc_determinization / gumbel_mcts_lite / one_step_rosmo (MECHANISM TEST ONLY: proxy value failed credibility gate)",
            "discrete_iql / discrete_cql / td3_bc_discrete / masked_ppo / masked_ppo_bc_warm (MECHANISM TEST ONLY: proxy reward, no credible value model, no OPE)",
            "cpsat_lineup / bwk_primal_dual / lazy_submodular_greedy / dron_opponent_embed / psro_lite_br / series_dp_full / blind_g7_batch (MECHANISM TEST ONLY: proxy coefficients/payoff/value)",
        ],
    }


def _task_table(result: BuildResult, algo_names: Sequence[str]) -> dict[str, Any]:
    from collections import Counter

    phases = Counter(t.phase for t in result.tasks)
    return {
        "n_decisions": len(result.tasks),
        "n_series": len({t.series_id for t in result.tasks}),
        "n_leagues": len({t.league_id for t in result.tasks}),
        "by_phase": dict(phases),
        "by_split": dict(Counter(t.spec.split for t in result.tasks)),
        "by_bo": dict(Counter(t.bo for t in result.tasks)),
        "by_ban_count": dict(Counter(t.ban_count for t in result.tasks)),
        "n_algorithms": len(algo_names),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    t_start = time.perf_counter()
    registry = algos.registry()
    algo_names = list(args.algorithms) if args.algorithms else list(registry)
    unknown = [n for n in algo_names if n not in registry]
    if unknown:
        raise SystemExit(f"unknown algorithms {unknown}; available: {sorted(registry)}")
    if args.baseline not in algo_names:
        raise SystemExit(f"baseline {args.baseline!r} is not in the algorithm list")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = _unique_paths(out_dir)

    builder = None if args.synthetic else (
        PeakTaskBuilder() if args.peak else TaskBuilder(games_path=args.games_path)
    )
    if builder is not None and args.league_id:
        builder.games = builder.games[
            builder.games["league_id"].astype(str) == str(args.league_id)
        ].reset_index(drop=True)
    if builder is not None and args.team_id:
        tid = str(args.team_id)
        team_cols = [c for c in ("blue_team_id", "red_team_id", "team1_id", "team2_id")
                     if c in builder.games.columns]
        mask = False
        for c in team_cols:
            mask = mask | (builder.games[c].astype(str) == tid)
        builder.games = builder.games[mask].reset_index(drop=True)
    cutoff = "synthetic" if args.synthetic else (builder.data_cutoff if builder else "")
    train_cutoff = args.train_cutoff or {"train": "2025-01-01", "val": "2026-09-01",
                    "test": "2026-09-01", "forward": "2026-10-01"}[args.split]

    all_events: list[dict[str, Any]] = []
    per_seed_overall: dict[int, dict[str, float]] = {}
    comparisons: dict[str, Any] = {}
    warnings: list[str] = []
    runtime_by_seed: dict[str, float] = {}
    build_info: dict[str, Any] = {}
    ilp_status_counts: dict[str, int] = {}
    rollout_events: list[dict[str, Any]] = []
    rollout_sequences: list[dict[str, Any]] = []
    rollout_diagnostics: dict[str, Any] = {}

    for seed in args.seeds:
        spec = TaskSpec(
            name=f"bench-{args.split}-{args.phase}-s{seed}",
            bo=args.bo,
            ban_count=args.ban_count,
            global_bp=not args.no_global_bp,
            blind_game7=args.blind_game7,
            info_mode=args.info_mode,
            horizon=args.horizon,
            split=args.split,
            window=(args.date_from, args.date_to) if (args.date_from or args.date_to) else None,
            order_source=args.order_source,
            as_of_date=args.as_of_date or DEFAULT_SPLIT_WINDOWS[args.split][1] or cutoff or "2026-12-01",
            sample_limit=None if args.sample <= 0 else args.sample,
            max_games=args.max_games,
            seed=seed,
            recent_window_days=args.recent_window_days,
        )
        seed_start = time.perf_counter()
        if args.synthetic:
            built = build_synthetic_tasks(args.sample, seed, spec)
        else:
            assert builder is not None
            built = builder.build(spec)
        warnings.extend(f"seed={seed}: {w}" for w in built.warnings)
        if args.phase != "any":
            built.tasks = [t for t in built.tasks if t.phase == args.phase]
            if not built.tasks:
                warnings.append(f"seed={seed}: no {args.phase} decisions; skipping")
                continue
        if not build_info:
            build_info = _task_table(built, algo_names)
            build_info.update({
                "n_games_considered": built.n_games_considered,
                "n_games_skipped": built.n_games_skipped,
                "skip_reasons": built.skip_reasons,
            })
        # S5: shrink only the *training* view; evaluation tasks stay on the full corpus.
        # T10: the peak builder supplies evaluation tasks, but learned priors
        # must come from the *pro* corpus — that is the transfer under test.
        train_builder = builder
        if args.peak and not args.synthetic:
            train_builder = TaskBuilder(games_path=args.games_path)
        if builder is not None and args.train_exclude_league_id:
            # Rebuild from the FULL corpus: ``builder`` may already be filtered
            # to the evaluation league by --league-id, and excluding that league
            # from an already-filtered frame would leave an empty training view.
            train_builder = TaskBuilder(games_path=args.games_path)
            xid = str(args.train_exclude_league_id)
            train_builder.games = train_builder.games[
                train_builder.games["league_id"].astype(str) != xid
            ].reset_index(drop=True)
        if builder is not None and args.train_fraction < 1.0:
            train_builder = copy.copy(train_builder)
            n_train = max(1, int(round(len(builder.games) * args.train_fraction)))
            train_builder.games = builder.games.sample(
                n=n_train, random_state=seed
            ).reset_index(drop=True)

        ctx = algos.AlgorithmContext(
            table=built.table,
            hero_ids=built.hero_ids or tuple(built.table.hero_ids),
            builder=None if args.synthetic else train_builder,
            train_cutoff=train_cutoff,
            recent_window_days=spec.recent_window_days,
        )
        ctx.listnet_temperature = args.listnet_temperature
        events: list[dict[str, Any]] = []
        if args.horizon == "full_series":
            re, rs, rd = rollout.rollout_games(built.tasks, algo_names, ctx)
            rollout_events.extend(re)
            rollout_sequences.extend(rs)
            rollout_diagnostics = rd
            # Map rollout events onto the standard event schema so the usual
            # summary / bootstrap path stays valid.
            std_cols = (*metrics.EVENT_COLUMNS, *metrics.METRIC_COLUMNS)
            events = [{k: e[k] for k in std_cols if k in e} for e in re]
            seq_sum = rollout.sequence_summary(rollout.to_sequence_frame(rs))
            for name, vals in seq_sum.items():
                for metric_name, value in vals.items():
                    per_seed_overall.setdefault(seed, {})[f"seq.{name}.{metric_name}"] = float(value)
        else:
            for task in built.tasks:
                for name in algo_names:
                    t0 = time.perf_counter()
                    probs = algos.run_algorithm(name, task, ctx)
                    latency = (time.perf_counter() - t0) * 1000.0
                    m = metrics.score_decision(probs, task.legal_mask, task.expert_index, latency)
                    events.append(metrics.make_event(name, task, m))
        for task in built.tasks:
            status = str(task.meta.get("ilp_status", "not_applicable"))
            key = status if status.startswith("greedy_fallback") else status
            ilp_status_counts[key] = ilp_status_counts.get(key, 0) + 1
        df = metrics.to_frame(events)
        summary = metrics.summarize(df)
        all_events.extend(events)
        for name, vals in summary["overall"].items():
            for metric_name, value in vals.items():
                per_seed_overall.setdefault(seed, {})[f"{name}.{metric_name}"] = float(value)
        runtime_by_seed[str(seed)] = round(time.perf_counter() - seed_start, 3)

        # Paired clustered comparison against the baseline on the two headline metrics.
        clusters, cluster_source = stats.resolve_clusters(
            [t.series_id for t in built.tasks], [t.league_id for t in built.tasks]
        )
        pair: dict[str, Any] = {"cluster_source": cluster_source, "n_clusters": len(set(clusters))}
        base_df = df[df["algorithm"] == args.baseline]
        for name in algo_names:
            if name == args.baseline:
                continue
            arm = df[df["algorithm"] == name]
            entry: dict[str, Any] = {}
            for metric_name in ("top3", "nll"):
                a = arm[metric_name].to_numpy(dtype=float)
                b = base_df[metric_name].to_numpy(dtype=float)
                boot = stats.paired_cluster_bootstrap(
                    a, b, clusters, n_boot=args.n_boot, ci=args.ci, seed=seed,
                )
                cm = stats.cluster_means(a - b, clusters)
                sgt = stats.sign_test(list(cm.values()))
                entry[metric_name] = {
                    "vs": args.baseline,
                    "delta": boot["delta"],
                    "ci": boot["ci"],
                    "ci_level": args.ci,
                    "n_clusters": boot["n_clusters"],
                    "sign_test": sgt,
                }
            entry["top3_wilson"] = stats.wilson_ci(
                int(arm["top3"].sum()), len(arm), z=1.96,
            )
            pair[name] = entry
        comparisons[str(seed)] = pair

    if not all_events:
        raise SystemExit("no decisions were produced; check --split / --sample / --synthetic")

    if args.horizon == "full_series" and args.phase != "any":
        raise SystemExit("full_series rollout requires --phase any (both ban and pick hands)")

    full_df = metrics.to_frame(all_events)
    full_summary = metrics.summarize(full_df)
    multi_seed = stats.multi_seed_summary(per_seed_overall)
    total_runtime = time.perf_counter() - t_start
    task_id = (
        "T03" if args.horizon == "full_series"
        else {"ban": "T01", "pick": "T02", "any": None}[args.phase]
    )
    seq_summary = (
        rollout.sequence_summary(rollout.to_sequence_frame(rollout_sequences))
        if rollout_sequences else {}
    )

    # Protocol §7.1 version chain: code commit, config hash and data version.
    # These are computed locally from repo-relative inputs; no path is emitted.
    from kplbp.bench.submission import sha256_file
    repo_root = Path(__file__).resolve().parents[3]  # src/kplbp/bench/runner.py -> repo root
    cfg_hash = hashlib.sha256(
        json.dumps(vars(args), sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    try:
        import subprocess
        code_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root,
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
    except Exception:
        code_commit = "unknown"
    games_path = args.games_path or (repo_root / "data" / "processed" / "games.parquet")
    data_version = sha256_file(games_path) if Path(games_path).exists() else "unknown"

    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "version_chain": {
            "code_commit": code_commit,
            "config_hash": cfg_hash,
            "data_version": data_version,
            "contract_version": PROTOCOL_VERSION,
        },
        "hok_v0_task_id": task_id,
        "horizon": args.horizon,
        "benchmark_scope": "HoKDraftBench v0 public behavioural-fidelity track; internal run, no public dataset or leaderboard",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_cutoff": cutoff,
        "seeds": list(args.seeds),
        "cli": {k: str(v) for k, v in vars(args).items()},
        "split_windows": DEFAULT_SPLIT_WINDOWS,
        "as_of_policy": {
            "snapshot_lag_days": SNAPSHOT_LAG_DAYS,
            "rule": "91m-style snapshot date <= decision date - 2 days; same-day games excluded from frequency priors",
            "source": "reports/research_conclusions_202611.md §1",
        },
        "reconstruction": "picks/bans are final sets; order rebuilt from build_sequence template",
        "tasks": build_info,
        "algorithms": [
            {
                "name": r.name,
                "description": r.description,
                "surrogate": r.surrogate,
                "reused_asset": r.reused_asset,
                "caveats": r.caveats,
            }
            for n in algo_names for r in [registry[n]]
        ],
        "baseline": args.baseline,
        "diagnostics": {
            "ilp_status_counts": ilp_status_counts,
            "rollout": rollout_diagnostics,
        },
        "sequence_summary": seq_summary,
        "negative_results": _negative_results(),
        "warnings": warnings,
        "runtime": {
            "total_seconds": round(total_runtime, 3),
            "per_seed_seconds": runtime_by_seed,
            "cpu_only": True,
        },
    }
    report = {
        "manifest": manifest,
        "summary": full_summary,
        "multi_seed": multi_seed,
        "paired_comparisons": comparisons,
        "sequence_summary": seq_summary,
    }

    paths["json"].write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    metrics.write_csv(full_df, paths["per_decision"])
    metrics.write_csv(metrics.summary_frame(full_summary), paths["summary"])
    if rollout_sequences:
        rollout.write_frames(
            rollout.to_event_frame(rollout_events),
            rollout.to_sequence_frame(rollout_sequences),
            out_dir,
            paths["json"].stem.removeprefix("bench_"),
        )

    print(f"[bench] protocol={PROTOCOL_VERSION} decisions={len(full_df) // len(algo_names)} "
          f"algorithms={len(algo_names)} seeds={args.seeds}")
    for name in algo_names:
        m = full_summary["overall"][name]
        print(f"[bench] {name:26s} top1={m['top1']:.3f} top3={m['top3']:.3f} "
              f"nll={m['nll']:.3f} brier={m['brier']:.3f} "
              f"ece={m['ece']:.3f} latency={m['latency_ms_mean']:.2f}ms")
    print(f"[bench] runtime={total_runtime:.2f}s")
    print(f"[bench] out: {paths['json']}")
    print(f"[bench] out: {paths['per_decision']}")
    print(f"[bench] out: {paths['summary']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
