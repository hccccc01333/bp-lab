"""Append-only JSONL store for findings, including negative results.

This library is the lab's memory: a future agent can query "capability" or
"OPE" before re-running a dead end.  Records are never overwritten; adding the
same ``id`` twice is a no-op, which makes seeding idempotent.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

FINDINGS_PATH: Path = Path(__file__).resolve().parent / "data" / "findings.jsonl"

REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "title",
    "task",
    "status",
    "evidence",
    "result",
    "scope",
    "reopen_conditions",
    "tags",
)


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Iterable):
        return [str(x) for x in value if str(x).strip()]
    return [str(value)]


def _ensure_path() -> Path:
    FINDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    return FINDINGS_PATH


def all_findings() -> list[dict[str, Any]]:
    """Return every stored finding; malformed lines are skipped, not fatal."""
    path = FINDINGS_PATH
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            out.append(record)
    return out


def add_finding(record: Mapping[str, Any]) -> dict[str, Any]:
    """Append a finding unless its ``id`` already exists; return the stored record.

    Missing optional fields are filled with explicit placeholders so the schema
    stays queryable.  ``id`` is derived from the title when omitted.
    """
    if not isinstance(record, Mapping) or not str(record.get("title", "")).strip():
        raise ValueError("a finding needs at least a non-empty title")
    existing = {str(f.get("id")) for f in all_findings()}
    slug = re.sub(r"[^a-z0-9]+", "-", str(record["title"]).lower()).strip("-")[:40]
    fid = str(record.get("id") or f"FND-{slug or 'untitled'}")

    now = datetime.now(timezone.utc).isoformat()
    stored: dict[str, Any] = {
        "id": fid,
        "title": str(record["title"]),
        "task": str(record.get("task", "unspecified")),
        "status": str(record.get("status", "unknown")),
        "evidence": _as_list(record.get("evidence")),
        "result": str(record.get("result", "")),
        "scope": str(record.get("scope", "")),
        "reopen_conditions": str(record.get("reopen_conditions", "Not specified.")),
        "tags": _as_list(record.get("tags")),
        "created_at": str(record.get("created_at") or now),
        "updated_at": now,
    }
    for key, value in record.items():
        if key not in stored:
            stored[key] = value

    if fid in existing:
        return next(f for f in all_findings() if str(f.get("id")) == fid)

    path = _ensure_path()
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(stored, ensure_ascii=False, default=str) + "\n")
    return stored


def query_findings(
    text: str,
    tags: str | Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Case-insensitive search over all textual fields.

    Every whitespace-separated term in ``text`` must appear somewhere in the
    record (AND).  When ``tags`` are given, at least one tag must match (OR).
    """
    terms = [t.lower() for t in str(text or "").split() if t.strip()]
    wanted = {t.lower() for t in _as_list(tags)}
    matches: list[dict[str, Any]] = []
    for finding in all_findings():
        haystack = " ".join(
            [str(finding.get(key, "")) for key in REQUIRED_FIELDS if key != "tags"]
            + _as_list(finding.get("tags"))
            + _as_list(finding.get("related_experiments"))
        ).lower()
        if any(term not in haystack for term in terms):
            continue
        if wanted and not (wanted & {t.lower() for t in _as_list(finding.get("tags"))}):
            continue
        matches.append(finding)
    return matches
