"""Cross-experiment comparison and leaderboard refresh."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from research.experiments.registry import ExperimentRegistry, short_key
from research.experiments.runner import DEFAULT_OUT_DIR
from research.reports.leaderboard import (
    COLUMNS,
    MISSING,
    build_leaderboard,
    leaderboard_rows,
    read_all_metrics,
    write_leaderboard,
)


_SEED_DIR = re.compile(r"^seed_(\d+)$")


def _fmt(value: Any, digits: int = 4) -> str:
    """Format an archived number, keeping missing values honest."""
    if value is None or isinstance(value, bool):
        return MISSING
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def read_archive_records(out_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Read flat and per-seed archives, preferring the configured primary seed.

    Old flat archives stay readable unchanged.  When ``multi_seed_summary.json``
    exists, the displayed top-3 / delta come from the primary seed while the
    cross-seed mean +/- sd are attached for the report.  No seed is imputed.
    """
    from research.reports.leaderboard import read_all_metrics

    root = Path(out_dir)
    records = read_all_metrics(root)
    if not root.is_dir():
        return records
    for eid_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        summary_path = eid_dir / "multi_seed_summary.json"
        if not summary_path.exists():
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(summary, Mapping) or not summary.get("per_seed"):
            continue
        eid = str(summary.get("experiment_id") or eid_dir.name)
        seed_dirs = {
            int(match.group(1)): path
            for path in eid_dir.iterdir()
            if path.is_dir() and (match := _SEED_DIR.match(path.name))
        }
        if not seed_dirs:
            continue
        flat = eid_dir / "metrics.json"
        primary_seed_config = 42
        if flat.exists():
            try:
                primary_seed_config = int(
                    json.loads(flat.read_text(encoding="utf-8")).get("seed", 42)
                )
            except (OSError, ValueError, TypeError):
                pass
        primary_seed = (
            primary_seed_config if primary_seed_config in seed_dirs else min(seed_dirs)
        )
        primary_path = seed_dirs[primary_seed] / "metrics.json"
        try:
            primary = json.loads(primary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        merged = dict(primary)
        stats = (summary.get("values") or {}).get("top3") or {}
        merged["seed_summary"] = {
            "n_seeds": summary.get("n_seeds"),
            "seeds": summary.get("seeds"),
            "primary_seed": primary_seed,
            "top3_mean": stats.get("mean"),
            "top3_sd": stats.get("sd"),
            "top3_min": stats.get("min"),
            "top3_max": stats.get("max"),
            "paired_delta_mean": (summary.get("paired_vs_a01") or {}).get("delta", {}).get("mean")
            if isinstance(summary.get("paired_vs_a01"), Mapping)
            else None,
            "paired_delta_sd": (summary.get("paired_vs_a01") or {}).get("delta", {}).get("sd")
            if isinstance(summary.get("paired_vs_a01"), Mapping)
            else None,
        }
        records[eid] = merged
    return records


def _detail_lines(eid: str, record: Mapping[str, Any] | None) -> list[str]:
    if record is None:
        return [f"### {eid}", "", f"- Status: `{MISSING}` (no archived record)", ""]
    comparison = record.get("comparison") or {}
    is_mapping = isinstance(comparison, Mapping)
    ci = comparison.get("ci") if is_mapping else None
    clusters = comparison.get("n_clusters", MISSING) if is_mapping else MISSING
    lines = [
        f"### {eid} — {record.get('algorithm', '?')}",
        "",
        f"- Verdict: `{record.get('verdict', '?')}` (status `{record.get('status', '?')}`)",
        f"- Top-3: {record.get('top3', MISSING)}; NLL: {record.get('nll', MISSING)}",
        f"- Paired delta vs {record.get('baseline', 'A01')}: "
        f"{comparison.get('delta', MISSING) if isinstance(comparison, Mapping) else MISSING}, "
        f"CI {ci if ci is not None else MISSING}, "
        f"clusters {clusters}",
        f"- Candidate coverage: {record.get('candidate_coverage', MISSING)}",
        f"- Runtime: {record.get('runtime_seconds', MISSING)}s",
        f"- Origin: `{record.get('rolling_origin', 'FINAL')}`, "
        f"seed `{record.get('seed', MISSING)}`, "
        f"max_train_tasks `{record.get('max_train_tasks', MISSING)}`",
    ]
    seeds = record.get("seed_summary") or {}
    if seeds:
        lines.append(
            f"- Seed mean +/- sd: {_fmt(seeds.get('top3_mean'))} "
            f"+/- {_fmt(seeds.get('top3_sd'))} "
            f"(n={seeds.get('n_seeds', MISSING)}, "
            f"primary seed {seeds.get('primary_seed', MISSING)}: "
            f"{_fmt(record.get('top3'))}; "
            f"paired delta mean {_fmt(seeds.get('paired_delta_mean'))} "
            f"+/- {_fmt(seeds.get('paired_delta_sd'))})"
        )
    lines.append("")
    return lines


def compare_experiments(
    ids: Sequence[str] | None = None,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    registry: ExperimentRegistry | None = None,
) -> dict[str, Any]:
    """Compare archived experiments and write ``comparison.md`` + leaderboard.

    Unrun experiments produce honest ``—`` rows.  The function never imputes a
    zero metric for a model that was not executed or could not be wired.
    """
    reg = registry or ExperimentRegistry()
    requested = list(ids) if ids else reg.ids()
    keys: list[str] = []
    for item in requested:
        key = short_key(item)
        if not key:
            raise KeyError(f"unknown experiment id: {item!r}")
        if key not in keys:
            keys.append(key)

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    records = read_archive_records(root)
    rows_by_eid = {row["experiment_id"]: row for row in leaderboard_rows(root)}
    wanted_eids = [reg.get(key)["experiment_id"] for key in keys]
    rows = [rows_by_eid.get(eid, {col: MISSING for col in COLUMNS}) for eid in wanted_eids]
    for row, eid in zip(rows, wanted_eids):
        row.setdefault("experiment_id", eid)
        record = records.get(eid) or {}
        seed_summary = record.get("seed_summary") or {}
        if seed_summary:
            # The leaderboard reader may have picked an arbitrary seed file;
            # show the configured primary seed plus its cross-seed dispersion.
            row["top3"] = _fmt(seed_summary.get("top3_mean"))
            row["delta vs A01"] = _fmt(seed_summary.get("paired_delta_mean"))
            row["status"] = (
                f"{record.get('status', '?')} / {record.get('verdict', '?')} "
                f"(seed mean +/- sd {_fmt(seed_summary.get('top3_mean'))} "
                f"+/- {_fmt(seed_summary.get('top3_sd'))}, "
                f"n={seed_summary.get('n_seeds', MISSING)})"
            )

    lines = [
        "# BP Research Lab V1 — Experiment Comparison",
        "",
        "> **DATA vs RESULTS separated.** Versions, split, ruleset and candidate pool are "
        "DATA declared in each `config.yaml`; the scores below are RESULTS under that "
        "protocol only. `—` = unrun/unavailable, never 0.",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "| " + " | ".join("---" for _ in COLUMNS) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(col, MISSING)) for col in COLUMNS) + " |")
    lines.extend(["", "## Per-experiment detail", ""])
    for eid in wanted_eids:
        lines.extend(_detail_lines(eid, records.get(eid)))

    markdown = "\n".join(lines) + "\n"
    comparison_path = root / "comparison.md"
    comparison_path.write_text(markdown, encoding="utf-8")
    leaderboard = build_leaderboard(root)
    leaderboard_path = write_leaderboard(root, leaderboard["markdown"])

    return {
        "ids": keys,
        "experiment_ids": wanted_eids,
        "rows": rows,
        "markdown": markdown,
        "missing": [eid for eid in wanted_eids if eid not in records],
        "leaderboard": leaderboard["rows"],
        "paths": {
            "comparison.md": str(comparison_path),
            "leaderboard.md": str(leaderboard_path),
        },
    }
