"""Command-line entry point for BP Research Lab V1.

``run`` defaults to the cleaned corpus declared in each config
(``validity: rework_tier_b``); ``unfiltered`` is a sensitivity arm, not a
headline result.  Data validity and RESULTS are always reported separately.

Examples::

    python -m research.cli list
    python -m research.cli run --ids A01 --synthetic --sample 120
    python -m research.cli compare --ids A01 A02
    python -m research.cli leaderboard
    python -m research.cli findings --query "capability"
    python -m research.cli findings-add --title "..." --result "..." \
        --reopen-conditions "..." --tags "negative_result"
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

# Allow `python -m research.cli ...` from a non-installed src-layout checkout.
from research.experiments.preflight import _ensure_project_src

_ensure_project_src()

from research.benchmarks.rolling import (  # noqa: E402
    DEFAULT_BLIND_GAMES_PATH,
    NOV_BLIND,
    ROLLING_ORIGINS,
    resolve_origin,
)
from research.experiments import (  # noqa: E402
    ExperimentRegistry,
    compare_experiments,
    preflight,
    run_experiment,
)
from research.experiments.runner import run_multi_seed  # noqa: E402
from research.findings import add_finding, query_findings, seed_findings  # noqa: E402
from research.reports import build_leaderboard, write_leaderboard

DEFAULT_OUT = Path("reports/research_lab")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m research.cli",
        description="BP Research Lab V1 — registration to leaderboard",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list registered experiments")

    run = sub.add_parser("run", help="preflight, train, evaluate and archive experiments")
    run.add_argument("--ids", nargs="+", required=True, help="A01 A02 ...")
    run.add_argument("--synthetic", action="store_true", help="use synthetic smoke-test data")
    run.add_argument("--sample", type=int, default=None, help="decision budget for the benchmark")
    run.add_argument(
        "--validity",
        default=None,
        help="override config validity for sensitivity runs (default: config's rework_tier_b)",
    )
    run.add_argument(
        "--meta-rate-mode",
        choices=("full_corpus", "lagged", "asof_full"),
        default="full_corpus",
        help="full_corpus=V1 leaky; lagged=V2 as-of from filtered corpus; "
             "asof_full=V4 as-of from full observable archive",
    )
    run.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    run.add_argument(
        "--origin",
        choices=tuple(ROLLING_ORIGINS),
        default="FINAL",
        help="rolling time window (default FINAL = unchanged V2 protocol)",
    )
    run.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="one seed for a flat archive, or several for per-seed archives",
    )
    run.add_argument(
        "--blind-test",
        action="store_true",
        help="evaluate on the 2026-11 games_with_nov corpus (never with --synthetic)",
    )
    run.add_argument(
        "--eval-games-path",
        default=None,
        help="second corpus for the evaluation split (default games_with_nov.parquet)",
    )
    run.add_argument(
        "--max-train-tasks",
        type=int,
        default=None,
        help="effective training budget override; e.g. 50000 for the full tier_b corpus",
    )

    compare = sub.add_parser("compare", help="compare archived experiments")
    compare.add_argument("--ids", nargs="+", default=None)
    compare.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)

    board = sub.add_parser("leaderboard", help="print/write the leaderboard")
    board.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)

    findings = sub.add_parser("findings", help="search the findings library")
    findings.add_argument("--query", default="", help="case-insensitive search terms")
    findings.add_argument("--tags", default=None, help="comma-separated tag filter (OR)")
    findings.add_argument("--no-seed", action="store_true", help="do not auto-seed on first use")

    add = sub.add_parser("findings-add", help="append a finding")
    add.add_argument("--title", required=True)
    add.add_argument("--id", default=None)
    add.add_argument("--task", default="coach_prediction")
    add.add_argument("--status", default="observation")
    add.add_argument("--result", default="")
    add.add_argument("--scope", default="")
    add.add_argument("--reopen-conditions", default="Not specified.")
    add.add_argument("--tags", default="")
    add.add_argument("--evidence", default="")
    return parser


def _cmd_list(args: argparse.Namespace) -> int:
    registry = ExperimentRegistry()
    print("key | experiment_id | algorithm | baseline")
    for cfg in registry.all():
        print(
            f"{cfg.get('experiment_key', '?')} | {cfg['experiment_id']} | "
            f"{cfg['algorithm']} | {cfg['baseline']}"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    registry = ExperimentRegistry()
    seeds = args.seeds or None
    multi = bool(seeds and len(seeds) > 1)
    origin_name = NOV_BLIND.name if args.blind_test else args.origin
    origin = resolve_origin(origin_name)

    for item in args.ids:
        cfg = registry.get(item)
        if args.validity:
            cfg["validity"] = args.validity
        if args.meta_rate_mode != "full_corpus":
            cfg["meta_rate_mode"] = args.meta_rate_mode
        if args.max_train_tasks is not None:
            cfg["max_train_tasks"] = args.max_train_tasks
        cfg["rolling_origin"] = origin.name
        if origin.name != "FINAL":
            cfg["split_windows"] = dict(origin.split_windows)
            cfg["as_of_date"] = origin.as_of_dates["test"]
        elif args.blind_test:
            cfg["split_windows"] = dict(origin.split_windows)
        if args.blind_test:
            cfg["blind_test"] = True
            cfg["eval_games_path"] = str(args.eval_games_path or DEFAULT_BLIND_GAMES_PATH)
            cfg["as_of_date"] = NOV_BLIND.as_of_dates["test"]
        elif args.eval_games_path:
            cfg["eval_games_path"] = str(args.eval_games_path)
        if seeds:
            cfg["seed"] = int(seeds[0])
            cfg["seeds_planned"] = [int(s) for s in seeds]

        check = preflight(
            cfg,
            synthetic=args.synthetic,
            origin=origin.name,
            blind_test=args.blind_test,
        )
        if not check.ok:
            print(f"[preflight] {item}: BLOCKED — {'; '.join(check.errors)}")
        for warning in check.warnings:
            print(f"[preflight] {item}: warning — {warning}")
        if not check.ok:
            print(f"[run] {item}: skipped (failed preflight is never silent)")
            continue
        if multi and item.upper().startswith("A06"):
            print(
                "[run] A06: skipped for multi-seed — unwired adapter yields "
                "pending_reproduction independent of seed; run a single seed instead"
            )
            continue

        print(
            f"[run] {item}: origin={origin.name} "
            f"max_train_tasks={cfg['max_train_tasks']} "
            f"seeds={cfg.get('seeds_planned') or [cfg['seed']]}"
        )
        if multi:
            summary = run_multi_seed(
                cfg,
                seeds,
                out_dir=args.out_dir,
                synthetic=args.synthetic,
                sample=args.sample,
                registry=registry,
            )
            stats = (summary.get("values") or {}).get(cfg["primary_metric"]) or {}
            print(
                f"[run] {summary.get('experiment_id')}: seed mean={stats.get('mean')} "
                f"sd={stats.get('sd')} n={stats.get('n')} "
                f"(per-seed archives under {args.out_dir / summary['experiment_id']})"
            )
            continue

        record = run_experiment(
            cfg, out_dir=args.out_dir, synthetic=args.synthetic, sample=args.sample
        )
        print(
            f"[run] {record['experiment_id']}: status={record['status']} "
            f"verdict={record['verdict']} top3={record.get('top3', '—')} "
            f"runtime={record['runtime_seconds']}s"
        )
        if record.get("failure_reason"):
            print(f"       failure_reason: {record['failure_reason']}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    result = compare_experiments(args.ids, out_dir=args.out_dir)
    print(result["markdown"])
    return 0


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    board = build_leaderboard(args.out_dir)
    path = write_leaderboard(args.out_dir, board["markdown"])
    print(board["markdown"])
    print(f"Written to {path}")
    return 0


def _cmd_findings(args: argparse.Namespace) -> int:
    if not args.no_seed:
        inserted = seed_findings()
        if inserted:
            print(f"[findings] seeded {inserted} baseline entries")
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()] or None
    matches = query_findings(args.query, tags=tags)
    print(f"{len(matches)} finding(s)")
    for finding in matches:
        print(
            f"- {finding['id']} [{finding['status']}] {finding['title']}\n"
            f"  result: {finding['result']}\n"
            f"  reopen: {finding['reopen_conditions']}"
        )
    return 0


def _cmd_findings_add(args: argparse.Namespace) -> int:
    record: dict[str, Any] = {
        "title": args.title,
        "task": args.task,
        "status": args.status,
        "result": args.result,
        "scope": args.scope,
        "reopen_conditions": args.reopen_conditions,
        "tags": [t.strip() for t in args.tags.split(",") if t.strip()],
        "evidence": [e.strip() for e in args.evidence.split(",") if e.strip()],
    }
    if args.id:
        record["id"] = args.id
    stored = add_finding(record)
    print(f"Added/kept finding {stored['id']}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch to a subcommand."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "list": _cmd_list,
        "run": _cmd_run,
        "compare": _cmd_compare,
        "leaderboard": _cmd_leaderboard,
        "findings": _cmd_findings,
        "findings-add": _cmd_findings_add,
    }
    return int(handlers[args.command](args))


if __name__ == "__main__":
    raise SystemExit(main())
