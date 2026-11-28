"""Leaderboard built exclusively from archived experiment records.

DATA (versions, split, ruleset, candidate pool) and RESULTS (metrics) are kept
separate.  A missing or unwireable model is shown as ``—``; zeros are never
invented because 0.000 top-3 would be a scientific claim we cannot support.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

MISSING = "—"

MODEL_LABELS: dict[str, str] = {
    "A01": "A01 Frequency / Markov",
    "A02": "A02 LightGBM Ranking",
    "A03": "A03 Hero Embedding + Linear",
    "A04": "A04 Two-Tower",
    "A05": "A05 Transformer",
    "A06": "A06 v29np (deployed reference)",
}

COLUMNS = ("model", "top3", "delta vs A01", "coverage", "status", "experiment_id")


def read_all_metrics(out_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Read every ``metrics.json`` under ``out_dir``, keyed by experiment id."""
    root = Path(out_dir)
    found: dict[str, dict[str, Any]] = {}
    if not root.is_dir():
        return found
    for path in sorted(root.rglob("metrics.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict):
            continue
        key = str(record.get("experiment_id") or path.parent.name)
        found[key] = record
    return found


def _number(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return MISSING
    try:
        text = f"{float(value):.4f}"
    except (TypeError, ValueError):
        return MISSING
    return text


def _delta(record: Mapping[str, Any] | None) -> str:
    if not record or record.get("status") != "ok":
        return MISSING
    comparison = record.get("comparison") or {}
    if not isinstance(comparison, Mapping) or "delta" not in comparison:
        return MISSING
    value = _number(comparison.get("delta"))
    if value == MISSING:
        return MISSING
    ci = comparison.get("ci")
    if isinstance(ci, (list, tuple)) and len(ci) >= 2:
        return f"{value} [{_number(ci[0])}, {_number(ci[1])}]"
    return value


def leaderboard_rows(out_dir: str | Path) -> list[dict[str, str]]:
    """One row per A01..A06, with honest placeholders for unrun experiments."""
    from research.experiments.registry import EXPERIMENTS, ExperimentRegistry

    records = read_all_metrics(out_dir)
    try:
        registry = ExperimentRegistry()
        expected = {
            key: cfg["experiment_id"] for key, cfg in (
                (key, registry.get(key)) for key in registry.ids()
            )
        }
    except Exception:  # noqa: BLE001 - registry fallback keeps leaderboard readable
        expected = {key: eid for key, (eid, _algo) in EXPERIMENTS.items()}

    rows: list[dict[str, str]] = []
    for key in sorted(set(expected) | set(EXPERIMENTS)):
        eid = expected.get(key, EXPERIMENTS.get(key, (key, ""))[0])
        label = MODEL_LABELS.get(key, f"{key} {eid}")
        record = records.get(eid)
        if record is None:
            status = "unavailable" if key == "A06" else "unrun"
            rows.append(
                {
                    "model": label,
                    "top3": MISSING,
                    "delta vs A01": MISSING,
                    "coverage": MISSING,
                    "status": status,
                    "experiment_id": eid,
                }
            )
            continue
        rows.append(
            {
                "model": label,
                "top3": _number(record.get("top3")),
                "delta vs A01": _delta(record),
                "coverage": _number(record.get("candidate_coverage")),
                "status": f"{record.get('status', '?')} / {record.get('verdict', '?')}",
                "experiment_id": eid,
            }
        )
    return rows


def render_leaderboard(rows: Sequence[Mapping[str, str]]) -> str:
    """Render the markdown table plus the DATA/RESULTS separation note."""
    lines = [
        "# BP Research Lab V1 — Leaderboard",
        "",
        "> **DATA vs RESULTS separated.** DATA = dataset/split/ruleset/candidate-pool "
        "declared in each archived `config.yaml`; RESULTS = the paired metrics below. "
        "Numbers are comparable only inside one protocol. `—` means unrun or unavailable; "
        "it is never 0.",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "| " + " | ".join("---" for _ in COLUMNS) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(col, MISSING)) for col in COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def build_leaderboard(out_dir: str | Path = "reports/research_lab") -> dict[str, Any]:
    """Return ``{rows, markdown, records}`` for all archived experiments."""
    rows = leaderboard_rows(out_dir)
    records = read_all_metrics(out_dir)
    data_lines = []
    for row in rows:
        record = records.get(row["experiment_id"])
        if record is None:
            data_lines.append(
                f"| {row['experiment_id']} | — | — | — | — | — | — |"
            )
        else:
            data_lines.append(
                "| {eid} | {ds} | {sp} | {rs} | {val} | {cp} | {syn} |".format(
                    eid=row["experiment_id"],
                    ds=record.get("dataset_version", MISSING),
                    sp=record.get("split_version", MISSING),
                    rs=record.get("ruleset", MISSING),
                    val=record.get("validity", MISSING),
                    cp=record.get("candidate_policy", MISSING),
                    syn=record.get("synthetic", MISSING),
                )
            )
    data_section = (
        "\n## Data manifest (from archived configs)\n\n"
        "| experiment_id | dataset | split | ruleset | validity | candidate pool | synthetic |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        + "\n".join(data_lines)
        + "\n"
    )
    markdown = render_leaderboard(rows) + data_section
    return {"rows": rows, "markdown": markdown, "records": records}


def write_leaderboard(
    out_dir: str | Path = "reports/research_lab", markdown: str | None = None
) -> Path:
    """Write ``<out_dir>/leaderboard.md`` and return its path."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    text = markdown if markdown is not None else build_leaderboard(root)["markdown"]
    path = root / "leaderboard.md"
    path.write_text(text, encoding="utf-8")
    return path
