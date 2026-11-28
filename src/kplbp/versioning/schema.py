"""Rolling version-integrity data contract (v1) -- schema, IO and validation.

This module is the single source of truth for the physical layout of the
versioning tables.  It has **no** dependency on the rest of ``kplbp`` and only
depends on pandas/pyarrow, so it can be imported by build scripts, the env and
the evaluation code alike.

Bitemporal convention
---------------------
* *valid time*   : ``valid_from`` / ``valid_to`` (left-closed, right-open).
                   The instant a hero revision was true in the game world.
* *transaction time*: ``ingested_at`` / append-only files.  When we learned it.

Dates are stored physically as parquet ``date32`` and represented in pandas as
tz-naive ``Timestamp`` at midnight.  ``as_of_ts`` is tz-aware in
``Asia/Shanghai``.  See ``docs/rolling_version_contract.md``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import date as _date, datetime as _datetime
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Contract constants
# --------------------------------------------------------------------------- #

CONTRACT_VERSION = "1.0.0"
DEFAULT_TZ = "Asia/Shanghai"

VERSIONING_DIR = Path("data/processed/versioning")
REPORTS_DIR = Path("reports/version_integrity")

CHANGE_CLASSES: tuple[str, ...] = (
    "new_hero",
    "rework",
    "mechanic",
    "major_numeric",
    "minor_numeric",
    "global_env",
    "bp_rule",
    "unknown",
)
DATE_PRECISIONS: tuple[str, ...] = ("day", "version_only", "unknown")
PATCH_SOURCES: tuple[str, ...] = ("camp", "tianyuan")
PATCH_SCOPES: tuple[str, ...] = ("tournament", "season", "match")
# first_seen MUST come from a source independent of match/BP data.  Using
# games / bp / heroes.parquet(first_year) is circular and is forbidden.
FIRST_SEEN_SOURCES: tuple[str, ...] = (
    "camp", "tianyuan", "patch_notes",
    "official_hero_launch_index", "official_hero_database",
    "media_full_hero_launch_timeline", "unknown",
)
INDEPENDENT_FIRST_SEEN_SOURCES: tuple[str, ...] = (
    "camp", "tianyuan", "patch_notes",
    "official_hero_launch_index", "official_hero_database",
    "media_full_hero_launch_timeline",
)
FIRST_SEEN_STATUSES: tuple[str, ...] = ("known", "unknown", "quarantined")
DATASET_QUALITIES: tuple[str, ...] = ("certified", "degraded")
DEFAULT_DATASET_QUALITY = "degraded"  # current ingest reality: no independent dates
BP_RULE_UNSUPPORTED = "rule_version_unsupported"
UNSUPPORTED_BAN_COUNTS: tuple[int, ...] = (0, 3)  # games.parquet eras: no verified template
SUPPORTED_SEQUENCE_TEMPLATES: tuple[str, ...] = ("kpl", "ranked_5", "unsupported")
DEFAULT_MIN_FIRST_SEEN_CONFIDENCE = 0.5
SEVERITY_MIN, SEVERITY_MAX = 0, 3
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Column:
    """One physical column of a contract table."""

    name: str
    dtype: str  # int64 | string | date | datetime | bool | float64 | list[str] | dict | json
    required: bool = True


TABLES: dict[str, tuple[Column, ...]] = {
    "hero_registry": (
        Column("hero_id", "int64"),
        Column("hero_name", "string"),
        Column("first_seen", "date", required=False),  # null iff source='unknown'
        Column("aliases", "list[str]"),
        Column("source", "string"),
        Column("first_seen_source", "string"),
        Column("first_seen_confidence", "float64"),
        Column("first_seen_status", "string"),  # known | unknown | quarantined
        Column("proxy_first_use_date", "date", required=False),  # UPPER BOUND only
    ),
    "patch_events": (
        Column("event_id", "string"),
        Column("source", "string"),
        Column("source_id", "string"),
        Column("hero_id", "int64", required=False),  # null = global event
        Column("version_label", "string"),
        Column("effective_date", "date"),
        Column("date_precision", "string"),
        Column("change_class", "string"),
        Column("severity", "int64"),
        Column("evidence", "string"),
        Column("raw_ref", "string"),
        Column("content_hash", "string"),
        Column("ingested_at", "string"),
    ),
    "hero_revision": (
        Column("hero_id", "int64"),
        Column("revision_id", "string"),
        Column("valid_from", "date"),
        Column("valid_to", "date", required=False),  # null = still valid
        Column("mechanism_break", "bool"),
        Column("revision_index", "int64"),
        Column("change_class", "string"),
        Column("first_change_id", "string"),
    ),
    "tournament_patch": (
        Column("scope", "string"),
        Column("scope_key", "string"),
        Column("patch_id", "string"),
        Column("effective_date", "date"),
        Column("source", "string"),
        Column("confidence", "float64"),
        Column("notes", "string"),
    ),
    "bp_decision_asof": (
        Column("decision_id", "string"),
        Column("match_id", "string"),
        Column("game_index", "int64"),
        Column("step", "int64"),
        Column("as_of_ts", "datetime"),
        Column("as_of_date", "date"),
        Column("revision_map", "dict"),
        Column("legal_hero_ids", "list[int]"),
        Column("feature_watermark", "date"),
        Column("expert_action", "int64"),
        Column("split", "string"),
        Column("data_version", "string"),  # golden-dataset row-level provenance
        Column("enactment_buffer_days", "int64"),  # announced date -> arena adoption
        Column("enactment_buffer_confidence", "float64"),  # <0.5 => audit list
        Column("first_seen_unverified", "bool"),
        Column("degraded_hero_ids", "list[int]"),
        Column("dataset_quality", "string"),  # certified | degraded
        Column("ban_count", "int64"),  # 0/3/4/5 from games.parquet
        Column("sequence_template", "string"),  # kpl | ranked_5 | unsupported
        Column("rule_version", "string"),  # rule_version_unsupported for 0/3-ban games
    ),
}

TABLE_NAMES: tuple[str, ...] = tuple(TABLES)

COLUMNS: dict[str, tuple[str, ...]] = {
    name: tuple(c.name for c in cols) for name, cols in TABLES.items()
}
DTYPES: dict[str, dict[str, str]] = {
    name: {c.name: c.dtype for c in cols} for name, cols in TABLES.items()
}
PRIMARY_KEYS: dict[str, tuple[str, ...]] = {
    "hero_registry": ("hero_id",),
    "patch_events": ("event_id",),
    "hero_revision": ("revision_id",),
    "tournament_patch": ("scope", "scope_key", "patch_id"),
    "bp_decision_asof": ("decision_id",),
}
DATE_COLUMNS: dict[str, tuple[str, ...]] = {
    "hero_registry": ("first_seen",),
    "patch_events": ("effective_date",),
    "hero_revision": ("valid_from", "valid_to"),
    "tournament_patch": ("effective_date",),
    "bp_decision_asof": ("as_of_date", "feature_watermark"),
}
DATETIME_COLUMNS: dict[str, tuple[str, ...]] = {
    "bp_decision_asof": ("as_of_ts",),
}
LIST_COLUMNS: dict[str, tuple[str, ...]] = {
    "hero_registry": ("aliases",),
    "bp_decision_asof": ("legal_hero_ids",),
}
DICT_COLUMNS: dict[str, tuple[str, ...]] = {
    "bp_decision_asof": ("revision_map",),
}
BUILD_MANIFEST_REQUIRED: tuple[str, ...] = (
    "data_version",
    "built_at",
    "source_files",
    "watermark",
    "row_counts",
    "contract_version",
)


# --------------------------------------------------------------------------- #
# Errors and reports
# --------------------------------------------------------------------------- #


class SchemaViolation(ValueError):
    """Raised when a table violates the contract.  Errors are accumulated."""

    def __init__(self, table: str, errors: list[str], warnings: list[str] | None = None):
        self.table = table
        self.errors = list(errors)
        self.warnings = list(warnings or [])
        detail = "\n".join(f"  - {e}" for e in self.errors) or "  - (no details)"
        super().__init__(f"schema violation in {table!r}:\n{detail}")

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return ValueError.__str__(self)


class RevisionAmbiguityError(SchemaViolation):
    """More than one revision covers the same as-of instant (contract breach)."""


@dataclass
class ValidationReport:
    """Collected, diagnosable validation issues for one table."""

    table: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def raise_if_invalid(self) -> ValidationReport:
        if self.errors:
            raise SchemaViolation(self.table, self.errors, self.warnings)
        return self


# --------------------------------------------------------------------------- #
# Scalar / column helpers
# --------------------------------------------------------------------------- #


def _is_na(value: Any) -> bool:
    if value is None or value is pd.NaT:
        return True
    try:
        result = pd.isna(value)
        return bool(result) if isinstance(result, (bool, type(pd.NA).__mro__[0])) else False
    except (TypeError, ValueError):
        return False


def coerce_date(value: Any, *, field: str = "date") -> pd.Timestamp | None:
    """Return a tz-naive midnight ``Timestamp`` in Asia/Shanghai terms.

    Accepts ``datetime.date``, ``datetime.datetime`` (tz-aware -> converted),
    ``pd.Timestamp`` and ISO ``YYYY-MM-DD`` strings.  Returns ``None`` for null.
    """
    if _is_na(value):
        return None
    if isinstance(value, pd.Timestamp):
        ts = value
    elif isinstance(value, _datetime):
        ts = pd.Timestamp(value)
    elif isinstance(value, _date):
        ts = pd.Timestamp(value)
    elif isinstance(value, str):
        try:
            ts = pd.Timestamp(value.strip())
        except (ValueError, TypeError) as exc:
            raise SchemaViolation(
                field, [f"cannot parse {field}={value!r} as a date ({exc})"]
            ) from exc
    else:
        raise SchemaViolation(
            field, [f"unsupported {field} type {type(value).__name__}: {value!r}"]
        )
    if ts.tzinfo is not None:
        ts = ts.tz_convert(DEFAULT_TZ).tz_localize(None)
    return ts.normalize()


def ensure_ts(value: Any, *, field: str = "as_of_ts") -> pd.Timestamp | None:
    """Return a tz-aware ``Asia/Shanghai`` timestamp (naive input assumed local)."""
    if _is_na(value):
        return None
    if isinstance(value, pd.Timestamp):
        ts = value
    elif isinstance(value, _datetime):
        ts = pd.Timestamp(value)
    elif isinstance(value, _date):
        ts = pd.Timestamp(value)
    elif isinstance(value, str):
        try:
            ts = pd.Timestamp(value.strip())
        except (ValueError, TypeError) as exc:
            raise SchemaViolation(
                field, [f"cannot parse {field}={value!r} as a timestamp ({exc})"]
            ) from exc
    else:
        raise SchemaViolation(
            field, [f"unsupported {field} type {type(value).__name__}: {value!r}"]
        )
    if ts.tzinfo is None:
        return ts.tz_localize(DEFAULT_TZ)
    return ts.tz_convert(DEFAULT_TZ)


def to_shanghai_date(value: Any, *, field: str = "at") -> pd.Timestamp | None:
    """As-of query helper: coerce to a Shanghai-local, tz-naive midnight."""
    ts = ensure_ts(value, field=field)
    if ts is None:
        return None
    return ts.tz_localize(None).normalize()


def quarantine_mask(patch_events: pd.DataFrame) -> pd.Series:
    """``True`` where an event is NOT trusted for timeline construction.

    Only ``date_precision == 'day'`` events may enter deterministic revision
    building.  Everything else (version-only/unknown, or missing precision) is
    quarantined: it stays in ``patch_events`` as provenance but never becomes a
    fact on the valid-time axis until a human promotes it to ``day``.
    """
    if "date_precision" not in patch_events.columns:
        raise SchemaViolation(
            "patch_events", ["missing column 'date_precision' required for quarantine"]
        )
    return patch_events["date_precision"].astype("object").ne("day")


# --------------------------------------------------------------------------- #
# Generic column checks
# --------------------------------------------------------------------------- #


def validate_columns(name: str, df: pd.DataFrame) -> ValidationReport:
    """Check required columns, order and unexpected extras."""
    report = ValidationReport(name)
    if not isinstance(df, pd.DataFrame):
        report.error(f"expected pandas.DataFrame, got {type(df).__name__}")
        return report
    expected = COLUMNS[name]
    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected]
    if missing:
        report.error(f"missing required column(s): {missing}")
    if extra:
        report.warn(f"unexpected column(s) ignored on write: {extra}")
    return report


def _check_values(
    report: ValidationReport,
    df: pd.DataFrame,
    column: str,
    predicate: Callable[[Any], bool],
    description: str,
    *,
    allow_null: bool = False,
    max_errors: int = 12,
) -> None:
    if column not in df.columns:
        return  # reported by validate_columns
    bad: list[str] = []
    for idx, value in df[column].items():
        if _is_na(value):
            if not allow_null:
                bad.append(f"row {idx!r}: null {column}")
        elif not predicate(value):
            bad.append(f"row {idx!r}: {column}={value!r} is not {description}")
        if len(bad) >= max_errors:
            break
    if bad:
        more = "" if len(bad) < max_errors else f" (stopped after {max_errors})"
        report.error(f"{'; '.join(bad)}{more}")


def _check_unique(
    report: ValidationReport, df: pd.DataFrame, columns: tuple[str, ...]
) -> None:
    if not all(c in df.columns for c in columns):
        return
    keys = [tuple(_key_part(v) for v in row) for row in df[list(columns)].itertuples(index=False, name=None)]
    seen: dict[tuple, int] = {}
    for i, key in enumerate(keys):
        if key in seen:
            report.error(f"duplicate primary key {columns}={key!r} at rows {seen[key]!r} and {i!r}")
        else:
            seen[key] = i


def _key_part(value: Any) -> Any:
    """Normalise a primary-key component for duplicate detection."""
    if _is_na(value):
        return None
    if isinstance(value, (_date, _datetime, pd.Timestamp)):
        ts = coerce_date(value)
        return ts.date().isoformat() if ts is not None else None
    if isinstance(value, str) and re.match(r"^\d{4}-\d{2}-\d{2}", value):
        try:
            ts = coerce_date(value)
            return ts.date().isoformat() if ts is not None else value
        except SchemaViolation:
            return value
    return value


def _is_int(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return True
    try:
        return bool(pd.api.types.is_integer(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def _is_str(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def _is_list_like(value: Any) -> bool:
    """Parquet round-trips turn list columns into numpy.ndarray."""
    return isinstance(value, (list, tuple, np.ndarray))


def _has_items(value: Any) -> bool:
    """Truth test for a list-like column without ndarray ambiguity."""
    return _is_list_like(value) and len(value) > 0


def _is_bool(value: Any) -> bool:
    return isinstance(value, (bool,)) or str(type(value)).endswith("bool'>")


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _is_hash(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value))


# --------------------------------------------------------------------------- #
# Per-table validators
# --------------------------------------------------------------------------- #


def validate_hero_registry(
    df: pd.DataFrame, *, raise_on_error: bool = True, **_: Any
) -> ValidationReport:
    report = validate_columns("hero_registry", df)
    _check_values(report, df, "hero_id", _is_int, "a non-null int64 hero id")
    _check_values(report, df, "hero_name", _is_str, "a non-empty string")
    _check_values(report, df, "source", _is_str, "a non-empty string")
    _check_values(
        report, df, "first_seen_source",
        lambda v: v in FIRST_SEEN_SOURCES,
        f"one of {FIRST_SEEN_SOURCES}; NEVER games/bp/heroes.parquet(first_year) -- circular",
    )
    _check_values(
        report, df, "first_seen_status",
        lambda v: v in FIRST_SEEN_STATUSES,
        f"one of {FIRST_SEEN_STATUSES}",
    )
    _check_values(
        report, df, "first_seen_confidence",
        lambda v: _is_number(v) and 0.0 <= float(v) <= 1.0,
        "a float in [0, 1]",
    )
    _check_values(
        report, df, "first_seen",
        lambda v: coerce_date(v, field="first_seen") is not None,
        "a parseable date or null for status unknown/quarantined",
        allow_null=True,
    )
    _check_values(
        report, df, "proxy_first_use_date",
        lambda v: coerce_date(v, field="proxy_first_use_date") is not None,
        "a parseable date or null; UPPER BOUND of launch date, NOT the launch date",
        allow_null=True,
    )
    for col in LIST_COLUMNS["hero_registry"]:
        _check_values(report, df, col, lambda v: _is_list_like(v), "a list of aliases")
    _check_unique(report, df, PRIMARY_KEYS["hero_registry"])

    # Three-state consistency.  unknown/quarantined heroes are KEPT in the pool
    # by default (degraded), never silently excluded -- that would empty the
    # golden dataset given the current ingest reality.
    needed = ("first_seen_status", "first_seen_source", "first_seen", "first_seen_confidence")
    if all(c in df.columns for c in needed):
        for idx, row in df.iterrows():
            status = row["first_seen_status"]
            src = row["first_seen_source"]
            seen = coerce_date(row["first_seen"], field="first_seen")
            conf = row["first_seen_confidence"]
            if status == "known":
                if src not in INDEPENDENT_FIRST_SEEN_SOURCES:
                    report.error(
                        f"row {idx!r}: first_seen_status='known' requires independent "
                        f"first_seen_source, got {src!r}"
                    )
                if seen is None:
                    report.error(
                        f"row {idx!r}: first_seen_status='known' requires non-null first_seen"
                    )
                if not _is_number(conf) or float(conf) <= 0.0:
                    report.error(
                        f"row {idx!r}: first_seen_status='known' requires confidence > 0, got {conf!r}"
                    )
            elif status in ("unknown", "quarantined"):
                if seen is not None:
                    report.error(
                        f"row {idx!r}: first_seen_status={status!r} requires first_seen=null "
                        "(do not self-prove from matches)"
                    )
                if _is_number(conf) and float(conf) != 0.0:
                    report.error(
                        f"row {idx!r}: first_seen_status={status!r} requires "
                        f"first_seen_confidence=0.0, got {conf!r}"
                    )
                if status == "unknown" and src in INDEPENDENT_FIRST_SEEN_SOURCES:
                    report.warn(
                        f"row {idx!r}: status='unknown' but source={src!r}; promote to 'known' "
                        "only after human confirmation"
                    )
    return report.raise_if_invalid() if raise_on_error else report


def validate_patch_events(
    df: pd.DataFrame, *, raise_on_error: bool = True, **_: Any
) -> ValidationReport:
    report = validate_columns("patch_events", df)
    for col in ("event_id", "source_id", "version_label", "evidence", "raw_ref", "ingested_at"):
        _check_values(report, df, col, _is_str, "a non-empty string")
    _check_values(report, df, "hero_id", _is_int, "an int64 hero id or null (global event)", allow_null=True)
    _check_values(report, df, "source", lambda v: v in PATCH_SOURCES, f"one of {PATCH_SOURCES}")
    _check_values(report, df, "date_precision", lambda v: v in DATE_PRECISIONS, f"one of {DATE_PRECISIONS}")
    _check_values(report, df, "change_class", lambda v: v in CHANGE_CLASSES, f"one of {CHANGE_CLASSES}")
    _check_values(
        report, df, "severity",
        lambda v: _is_int(v) and SEVERITY_MIN <= int(v) <= SEVERITY_MAX,
        f"an int in [{SEVERITY_MIN}, {SEVERITY_MAX}]",
    )
    _check_values(report, df, "content_hash", _is_hash, "a 64-char lowercase sha256 hex")
    _check_values(
        report, df, "ingested_at",
        lambda v: isinstance(v, str) and ensure_ts(v, field="ingested_at") is not None,
        "an ISO-8601 timestamp",
    )
    for col in DATE_COLUMNS["patch_events"]:
        _check_values(
            report, df, col, lambda v: coerce_date(v, field=col) is not None,
            "a parseable date (use a documented placeholder for quarantined events)",
        )
    _check_unique(report, df, PRIMARY_KEYS["patch_events"])
    # Quarantine consistency: an imprecise event must say so in evidence.
    if "date_precision" in df.columns and "evidence" in df.columns:
        for idx, row in df.iterrows():
            if row.get("date_precision") in ("version_only", "unknown"):
                ev = row.get("evidence")
                if not isinstance(ev, str) or "QUARANTINE" not in ev:
                    report.warn(
                        f"row {idx!r}: imprecise date_precision={row.get('date_precision')!r} "
                        "should mark evidence with 'QUARANTINE'"
                    )
    return report.raise_if_invalid() if raise_on_error else report


def validate_hero_revision(
    df: pd.DataFrame, *, registry: pd.DataFrame | None = None, raise_on_error: bool = True, **_: Any
) -> ValidationReport:
    """Validate revision rows, including gap/overlap-free per-hero intervals."""
    report = validate_columns("hero_revision", df)
    _check_values(report, df, "hero_id", _is_int, "a non-null int64 hero id")
    for col in ("revision_id", "change_class", "first_change_id"):
        _check_values(report, df, col, _is_str, "a non-empty string")
    _check_values(report, df, "mechanism_break", _is_bool, "a bool")
    _check_values(report, df, "revision_index", _is_int, "an int64 index")
    _check_values(report, df, "change_class", lambda v: v in CHANGE_CLASSES, f"one of {CHANGE_CLASSES}")
    _check_values(
        report, df, "valid_from", lambda v: coerce_date(v, field="valid_from") is not None, "a parseable date"
    )
    for col in ("valid_to",):
        if col in df.columns:
            _check_values(
                report, df, col,
                lambda v: coerce_date(v, field=col) is not None,
                "a parseable date or null (still valid)",
                allow_null=True,
            )
    _check_unique(report, df, PRIMARY_KEYS["hero_revision"])

    if "hero_id" in df.columns and "valid_from" in df.columns and "valid_to" in df.columns:
        for hero_id, group in df.groupby("hero_id", dropna=False, sort=True):
            g = group.sort_values("valid_from", kind="mergesort")
            starts = [coerce_date(v, field="valid_from") for v in g["valid_from"]]
            for i, (idx, row) in enumerate(g.iterrows()):
                start = starts[i]
                end = coerce_date(row["valid_to"], field="valid_to")
                if start is None:
                    continue
                if end is not None and end <= start:
                    report.error(
                        f"hero {hero_id!r} row {idx!r}: valid_to {end.date()} must be > "
                        f"valid_from {start.date()} (right-open interval)"
                    )
                if i < len(g) - 1:
                    nxt = starts[i + 1]
                    if end is None:
                        report.error(
                            f"hero {hero_id!r} row {idx!r}: non-last revision has null valid_to; "
                            "only the final revision may be open-ended"
                        )
                    elif nxt is not None and end != nxt:
                        relation = "overlap" if end > nxt else "gap"
                        report.error(
                            f"hero {hero_id!r}: {relation} between revision {i!r} "
                            f"(valid_to={end.date()}) and revision {i + 1!r} "
                            f"(valid_from={nxt.date()}); intervals must be contiguous"
                        )
            # revision_index must follow valid_from order, step 1.
            if "revision_index" in g.columns:
                indices = list(g["revision_index"])
                for i in range(1, len(indices)):
                    prev, cur = indices[i - 1], indices[i]
                    if _is_int(prev) and _is_int(cur) and int(cur) != int(prev) + 1:
                        report.error(
                            f"hero {hero_id!r}: revision_index jumps {prev!r} -> {cur!r} "
                            "in valid_from order; expected +1"
                        )
                if indices and _is_int(indices[0]) and int(indices[0]) != 0:
                    report.warn(f"hero {hero_id!r}: revision_index starts at {indices[0]!r}, expected 0")

    if registry is not None:
        _check_registry_alignment(report, df, registry)
    return report.raise_if_invalid() if raise_on_error else report


def _check_registry_alignment(
    report: ValidationReport, revisions: pd.DataFrame, registry: pd.DataFrame
) -> None:
    if "hero_id" not in registry.columns or "first_seen" not in registry.columns:
        return
    first_seen: dict[Any, pd.Timestamp | None] = {}
    for hid, value in zip(registry["hero_id"], registry["first_seen"]):
        first_seen[hid] = coerce_date(value, field="first_seen")
    for hid in revisions["hero_id"].dropna().unique():
        if hid not in first_seen:
            report.warn(f"hero {hid!r} has revisions but no registry row")
            continue
        group = revisions[revisions["hero_id"] == hid]
        first = group.sort_values("valid_from", kind="mergesort")["valid_from"].iloc[0]
        expected = first_seen[hid]
        actual = coerce_date(first, field="valid_from")
        if expected is not None and actual is not None and actual != expected:
            report.error(
                f"hero {hid!r}: first revision valid_from={actual.date()} "
                f"!= registry first_seen={expected.date()}"
            )


def validate_tournament_patch(
    df: pd.DataFrame, *, raise_on_error: bool = True, **_: Any
) -> ValidationReport:
    report = validate_columns("tournament_patch", df)
    for col in ("scope", "scope_key", "patch_id", "source"):
        _check_values(report, df, col, _is_str, "a non-empty string")
    _check_values(report, df, "scope", lambda v: v in PATCH_SCOPES, f"one of {PATCH_SCOPES}")
    _check_values(report, df, "confidence", lambda v: _is_number(v) and 0.0 <= float(v) <= 1.0, "a float in [0, 1]")
    _check_values(
        report, df, "effective_date",
        lambda v: coerce_date(v, field="effective_date") is not None, "a parseable date",
    )
    if "notes" in df.columns:
        _check_values(report, df, "notes", lambda v: isinstance(v, str), "a string", allow_null=True)
    _check_unique(report, df, PRIMARY_KEYS["tournament_patch"])
    return report.raise_if_invalid() if raise_on_error else report


def validate_bp_decision_asof(
    df: pd.DataFrame, *, raise_on_error: bool = True, **_: Any
) -> ValidationReport:
    report = validate_columns("bp_decision_asof", df)
    for col in ("decision_id", "match_id", "split"):
        _check_values(report, df, col, _is_str, "a non-empty string")
    for col in ("game_index", "step", "expert_action", "enactment_buffer_days", "ban_count"):
        _check_values(report, df, col, _is_int, "an int64 value")
    _check_values(
        report, df, "ban_count",
        lambda v: _is_int(v) and int(v) >= 0,
        "an int >= 0 (0/3/4/5 eras from games.parquet)",
        allow_null=True,
    )
    for col in ("sequence_template", "rule_version"):
        _check_values(report, df, col, _is_str, "a non-empty string")
    _check_values(
        report, df, "sequence_template",
        lambda v: v in SUPPORTED_SEQUENCE_TEMPLATES,
        f"one of {SUPPORTED_SEQUENCE_TEMPLATES}",
        allow_null=True,
    )
    _check_values(report, df, "game_index", lambda v: _is_int(v) and int(v) >= 1, "game_index >= 1", allow_null=True)
    _check_values(report, df, "step", lambda v: _is_int(v) and int(v) >= 0, "step >= 0", allow_null=True)
    _check_values(
        report, df, "enactment_buffer_days",
        lambda v: _is_int(v) and int(v) >= 0,
        "an int >= 0 (announcement-to-arena buffer; never negative)",
        allow_null=True,
    )
    _check_values(
        report, df, "enactment_buffer_confidence",
        lambda v: _is_number(v) and 0.0 <= float(v) <= 1.0,
        "a float in [0, 1] (<0.5 => low-confidence audit list)",
    )
    _check_values(report, df, "data_version", _is_hash, "a 64-char lowercase sha256 hex")
    _check_values(
        report, df, "dataset_quality",
        lambda v: v in DATASET_QUALITIES,
        f"one of {DATASET_QUALITIES}",
    )
    _check_values(report, df, "first_seen_unverified", _is_bool, "a bool")
    _check_values(
        report, df, "degraded_hero_ids",
        lambda v: _is_list_like(v), "a list of int hero ids",
    )
    qcols = ("degraded_hero_ids", "first_seen_unverified", "dataset_quality")
    if all(c in df.columns for c in qcols):
        for idx, row in df.iterrows():
            degraded = row["degraded_hero_ids"]
            unverified = row["first_seen_unverified"]
            quality = row["dataset_quality"]
            if _has_items(degraded) and not unverified:
                report.error(
                    f"row {idx!r}: degraded_hero_ids non-empty but first_seen_unverified=False"
                )
            if unverified and quality == "certified":
                report.error(
                    f"row {idx!r}: first_seen_unverified=True is incompatible with dataset_quality='certified'"
                )
    # BP rule eras: 0/3-ban games have no verified template -> must be marked
    # unsupported instead of silently inheriting the default 4/5-ban rules.
    if all(c in df.columns for c in ("ban_count", "rule_version")):
        for idx, row in df.iterrows():
            ban, rv = row["ban_count"], row["rule_version"]
            if _is_int(ban) and int(ban) in UNSUPPORTED_BAN_COUNTS:
                if rv != BP_RULE_UNSUPPORTED:
                    report.error(
                        f"row {idx!r}: ban_count={ban} requires rule_version="
                        f"{BP_RULE_UNSUPPORTED!r}, got {rv!r} "
                        "(do not apply a default rule to an unverified era)"
                    )
            elif _is_int(ban) and rv == BP_RULE_UNSUPPORTED:
                report.warn(
                    f"row {idx!r}: rule_version={BP_RULE_UNSUPPORTED!r} "
                    f"with ban_count={ban}; verify the BP-rule era"
                )
    _check_values(
        report, df, "as_of_ts", lambda v: ensure_ts(v, field="as_of_ts") is not None, "an ISO timestamp"
    )
    for col in ("as_of_date", "feature_watermark"):
        _check_values(
            report, df, col, lambda v: coerce_date(v, field=col) is not None, "a parseable date"
        )
    _check_values(report, df, "revision_map", lambda v: isinstance(v, dict), "a dict {hero_id: revision_id}")
    _check_values(report, df, "legal_hero_ids", lambda v: _is_list_like(v), "a list of int hero ids")
    _check_unique(report, df, PRIMARY_KEYS["bp_decision_asof"])

    # Leakage gate: features must never be newer than the decision instant.
    if all(c in df.columns for c in ("as_of_ts", "as_of_date", "feature_watermark")):
        for idx, row in df.iterrows():
            as_of = to_shanghai_date(row["as_of_ts"], field="as_of_ts")
            declared = coerce_date(row["as_of_date"], field="as_of_date")
            watermark = coerce_date(row["feature_watermark"], field="feature_watermark")
            if as_of is not None and declared is not None and as_of != declared:
                report.error(
                    f"row {idx!r}: as_of_date={declared.date()} disagrees with "
                    f"as_of_ts->{as_of.date()} in {DEFAULT_TZ}"
                )
            if watermark is not None and declared is not None and watermark > declared:
                report.error(
                    f"row {idx!r}: feature_watermark={watermark.date()} is AFTER "
                    f"as_of_date={declared.date()} -- lookahead leakage"
                )
    return report.raise_if_invalid() if raise_on_error else report


_VALIDATORS: dict[str, Callable[..., ValidationReport]] = {
    "hero_registry": validate_hero_registry,
    "patch_events": validate_patch_events,
    "hero_revision": validate_hero_revision,
    "tournament_patch": validate_tournament_patch,
    "bp_decision_asof": validate_bp_decision_asof,
}


def validate_table(
    name: str,
    df: pd.DataFrame,
    *,
    registry: pd.DataFrame | None = None,
    raise_on_error: bool = True,
) -> ValidationReport:
    """Dispatch to the validator for ``name``."""
    if name not in _VALIDATORS:
        raise SchemaViolation(name, [f"unknown table {name!r}; expected one of {TABLE_NAMES}"])
    return _VALIDATORS[name](df, registry=registry, raise_on_error=raise_on_error)


def validate_references(
    *,
    registry: pd.DataFrame,
    patch_events: pd.DataFrame,
    revisions: pd.DataFrame,
    raise_on_error: bool = True,
) -> ValidationReport:
    """Cross-table referential integrity (kept separate from per-table checks)."""
    report = ValidationReport("cross_reference")
    known_events = set(patch_events.get("event_id", pd.Series(dtype="object")).dropna())
    known_heroes = set(registry.get("hero_id", pd.Series(dtype="int64")).dropna())
    for idx, row in revisions.iterrows():
        cid = row.get("first_change_id")
        if isinstance(cid, str) and cid and cid not in known_events:
            report.error(f"hero_revision row {idx!r}: first_change_id={cid!r} not in patch_events.event_id")
    for idx, hid in enumerate(patch_events.get("hero_id", pd.Series(dtype="object"))):
        if not _is_na(hid) and hid not in known_heroes:
            report.warn(f"patch_events row {idx!r}: hero_id={hid!r} not in hero_registry")
    return report.raise_if_invalid() if raise_on_error else report


def unverified_hero_ids(
    registry: pd.DataFrame,
    *,
    min_confidence: float = DEFAULT_MIN_FIRST_SEEN_CONFIDENCE,
) -> list[int]:
    """Heroes whose ``first_seen`` is not backed by an independent source.

    These are isolated by default: ``asof_legal_pool`` excludes them unless the
    caller explicitly opts into ``include_unverified=True`` (sensitivity only).
    """
    if "hero_id" not in registry.columns:
        raise SchemaViolation("hero_registry", ["missing 'hero_id' column"])
    has_status = "first_seen_status" in registry.columns
    has_src = "first_seen_source" in registry.columns
    has_conf = "first_seen_confidence" in registry.columns
    has_seen = "first_seen" in registry.columns
    out: list[int] = []
    for _, row in registry.iterrows():
        if has_status:
            # Three-state: anything not 'known' is unverified.  'unknown' is
            # KEPT in the pool (degraded); 'quarantined' is excluded by asof.
            if row["first_seen_status"] not in ("known",):
                out.append(int(row["hero_id"]))
            continue
        # Backward compatibility for pre-v1.2 registries without status.
        src = row["first_seen_source"] if has_src else "unknown"
        conf = row["first_seen_confidence"] if has_conf else 0.0
        seen = coerce_date(row["first_seen"], field="first_seen") if has_seen else None
        if (
            src not in INDEPENDENT_FIRST_SEEN_SOURCES
            or seen is None
            or not _is_number(conf)
            or float(conf) < min_confidence
        ):
            out.append(int(row["hero_id"]))
    return out


def quarantined_hero_ids(registry: pd.DataFrame) -> list[int]:
    """Heroes with conflicting launch evidence -- hard-excluded from the pool."""
    if "hero_id" not in registry.columns:
        raise SchemaViolation("hero_registry", ["missing 'hero_id' column"])
    if "first_seen_status" not in registry.columns:
        return []
    return [
        int(row["hero_id"])
        for _, row in registry.iterrows()
        if row["first_seen_status"] == "quarantined"
    ]


def low_confidence_buffer_decisions(
    decisions: pd.DataFrame, *, min_confidence: float = 0.5
) -> pd.DataFrame:
    """Rows whose enactment buffer is a guess -> ``low_confidence_buffer.csv``."""
    cols = [
        "decision_id", "data_version", "enactment_buffer_days",
        "enactment_buffer_confidence",
    ]
    if "enactment_buffer_confidence" not in decisions.columns:
        return pd.DataFrame(columns=cols)
    mask = decisions["enactment_buffer_confidence"].map(
        lambda v: (not _is_number(v)) or float(v) < min_confidence
    )
    present = [c for c in cols if c in decisions.columns]
    return decisions.loc[mask, present].reset_index(drop=True)


def validate_manifest_alignment(
    manifest: Mapping[str, Any],
    decisions: pd.DataFrame,
    *,
    contract_version: str = CONTRACT_VERSION,
    raise_on_error: bool = True,
) -> ValidationReport:
    """Golden-dataset gate: every decision row must match the manifest."""
    report = ValidationReport("manifest_alignment")
    mv = manifest.get("data_version")
    if not _is_hash(str(mv or "")):
        report.error(f"manifest data_version={mv!r} is not a 64-char sha256 hex")
    if manifest.get("contract_version") != contract_version:
        report.error(
            f"contract_version mismatch: manifest={manifest.get('contract_version')!r} "
            f"expected={contract_version!r}"
        )
    for key in (
        "enactment_buffer_days", "enactment_buffer_confidence",
        "base_lag_days", "dataset_quality",
    ):
        if key not in manifest:
            report.error(f"manifest missing required provenance key {key!r}")
    if (
        "dataset_quality" in manifest
        and "dataset_quality" in decisions.columns
        and manifest["dataset_quality"] not in DATASET_QUALITIES
    ):
        report.error(f"manifest dataset_quality={manifest['dataset_quality']!r} is not certified/degraded")
    if "data_version" not in decisions.columns:
        report.error("bp_decision_asof is missing 'data_version' column")
    elif mv is not None:
        bad = [idx for idx, v in decisions["data_version"].items() if v != mv]
        if bad:
            report.error(
                f"{len(bad)} decision row(s) have data_version != manifest "
                f"{mv!r}; first offending indices: {bad[:5]}"
            )
    if "enactment_buffer_days" in manifest and "enactment_buffer_days" in decisions.columns:
        expected = manifest["enactment_buffer_days"]
        bad = [
            idx for idx, v in decisions["enactment_buffer_days"].items()
            if not (_is_int(v) and int(v) == int(expected))
        ]
        if bad:
            report.error(
                f"{len(bad)} decision row(s) have enactment_buffer_days != manifest "
                f"{expected!r}; first offending indices: {bad[:5]}"
            )
    if "dataset_quality" in manifest and "dataset_quality" in decisions.columns:
        expected_q = manifest["dataset_quality"]
        bad = [idx for idx, v in decisions["dataset_quality"].items() if v != expected_q]
        if bad:
            report.error(
                f"{len(bad)} decision row(s) have dataset_quality != manifest "
                f"{expected_q!r}; first offending indices: {bad[:5]}"
            )
    counts = manifest.get("row_counts", {})
    if "bp_decision_asof" in counts and int(counts["bp_decision_asof"]) != len(decisions):
        report.error(
            f"row_counts['bp_decision_asof']={counts['bp_decision_asof']} but "
            f"decisions table has {len(decisions)} rows"
        )
    return report.raise_if_invalid() if raise_on_error else report


# --------------------------------------------------------------------------- #
# IO (append-only helpers)
# --------------------------------------------------------------------------- #


def _check_name(name: str) -> None:
    if name not in TABLES:
        raise SchemaViolation(name, [f"unknown table {name!r}; expected one of {TABLE_NAMES}"])


def _normalise_frame(name: str, df: pd.DataFrame) -> pd.DataFrame:
    out = df.loc[:, list(COLUMNS[name])].copy()
    for col in DATE_COLUMNS.get(name, ()):
        out[col] = out[col].map(lambda v: None if _is_na(v) else coerce_date(v, field=col))
    for col in DATETIME_COLUMNS.get(name, ()):
        out[col] = out[col].map(lambda v: None if _is_na(v) else ensure_ts(v, field=col))
    for col in LIST_COLUMNS.get(name, ()):
        out[col] = out[col].map(
            lambda v: [] if v is None or _is_na(v) else (v if isinstance(v, list) else list(v))
        )
    for col in DICT_COLUMNS.get(name, ()):
        out[col] = out[col].map(lambda v: {} if v is None or _is_na(v) else dict(v))
    return out


def read_table(name: str, path: str | Path, *, validate: bool = True) -> pd.DataFrame:
    """Read a contract parquet table with canonical columns/dtypes."""
    _check_name(name)
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{name}: no parquet at {path}")
    df = pd.read_parquet(path)
    missing = [c for c in COLUMNS[name] if c not in df.columns]
    if missing:
        raise SchemaViolation(name, [f"parquet {path} missing columns: {missing}"])
    df = _normalise_frame(name, df)
    if validate:
        validate_table(name, df, raise_on_error=True)
    return df


def write_table(
    name: str, df: pd.DataFrame, path: str | Path, *, validate: bool = True
) -> Path:
    """Validate and write a contract table as parquet (date -> date32)."""
    _check_name(name)
    if validate:
        validate_table(name, df, raise_on_error=True)
    out = _normalise_frame(name, df)
    for col in DATE_COLUMNS.get(name, ()):
        out[col] = out[col].map(lambda v: None if v is None else v.date())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(Path(path), index=False)
    return Path(path)


def append_table(
    name: str,
    new_rows: pd.DataFrame,
    path: str | Path,
    *,
    keys: tuple[str, ...] | None = None,
) -> Path:
    """Append-only write: refuses to duplicate existing primary keys."""
    _check_name(name)
    pk = keys or PRIMARY_KEYS[name]
    path = Path(path)
    if path.exists():
        old = read_table(name, path, validate=False)
        combined = pd.concat([old, new_rows], ignore_index=True)
    else:
        combined = new_rows
    # Duplicate check on the union (covers duplicates inside new_rows too).
    probe = ValidationReport(name)
    _check_unique(probe, combined, pk)
    if probe.errors:
        raise SchemaViolation(name, probe.errors)
    return write_table(name, combined, path)


# --------------------------------------------------------------------------- #
# data_version / build_manifest
# --------------------------------------------------------------------------- #


def _jsonable(value: Any) -> Any:
    if value is None or value is pd.NaT or _is_na(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat() if value.time() == pd.Timestamp("00:00").time() else value.isoformat()
    if isinstance(value, (_date, _datetime)):
        return value.isoformat()
    if _is_list_like(value):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return None if math.isnan(f) else f
    if isinstance(value, str):
        return value
    return str(value)


def table_hash(df: pd.DataFrame, name: str) -> str:
    """Deterministic sha256 of a table's canonical (sorted) JSON encoding."""
    _check_name(name)
    records = [
        {col: _jsonable(row[i]) for i, col in enumerate(COLUMNS[name])}
        for row in df.loc[:, list(COLUMNS[name])].itertuples(index=False, name=None)
    ]
    pk = list(PRIMARY_KEYS[name])
    records.sort(key=lambda r: json.dumps([r.get(k) for k in pk], ensure_ascii=False, sort_keys=True))
    payload = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_data_version(
    tables: Mapping[str, pd.DataFrame], *, contract_version: str = CONTRACT_VERSION
) -> str:
    """Content-addressed version of the whole derived dataset."""
    hashes = {name: table_hash(df, name) for name, df in tables.items()}
    payload = json.dumps(
        {"contract_version": contract_version, "tables": hashes},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(
    path: str | Path,
    tables: Mapping[str, pd.DataFrame],
    *,
    source_files: list[str | Path],
    watermark: str | _date,
    enactment_buffer_days: int = 0,
    enactment_buffer_confidence: float = 1.0,
    base_lag_days: int = 0,
    data_version: str | None = None,
    table_data_version: str | None = None,
    dataset_quality: str = DEFAULT_DATASET_QUALITY,
    contract_version: str = CONTRACT_VERSION,
) -> dict[str, Any]:
    """Build and write ``build_manifest.json`` (records lag/buffer provenance)."""
    if not _is_int(enactment_buffer_days) or int(enactment_buffer_days) < 0:
        raise SchemaViolation("build_manifest", ["enactment_buffer_days must be an int >= 0"])
    if not _is_number(enactment_buffer_confidence) or not 0.0 <= float(enactment_buffer_confidence) <= 1.0:
        raise SchemaViolation("build_manifest", ["enactment_buffer_confidence must be a float in [0, 1]"])
    if not _is_int(base_lag_days):
        raise SchemaViolation("build_manifest", ["base_lag_days must be an int"])
    if dataset_quality not in DATASET_QUALITIES:
        raise SchemaViolation(
            "build_manifest",
            [f"dataset_quality must be one of {DATASET_QUALITIES}, got {dataset_quality!r}"],
        )
    if data_version is not None and not _is_hash(str(data_version)):
        raise SchemaViolation("build_manifest", ["data_version must be a 64-char sha256 hex"])
    if table_data_version is not None and not _is_hash(str(table_data_version)):
        raise SchemaViolation("build_manifest", ["table_data_version must be a 64-char sha256 hex"])
    content_version = compute_data_version(tables, contract_version=contract_version)
    resolved_table_version = table_data_version or content_version
    # data_version = build trigger key (inputs+code) when supplied by rolling.py;
    # falls back to content hash for standalone use.
    resolved_data_version = data_version or resolved_table_version
    manifest: dict[str, Any] = {
        "data_version": resolved_data_version,
        "table_data_version": resolved_table_version,
        "built_at": ensure_ts(pd.Timestamp.now(), field="built_at").isoformat(),
        "source_files": [
            {
                "path": str(Path(p)),
                "sha256": _sha256_file(p),
                "rows": int(len(pd.read_csv(p, nrows=0).columns)) if str(p).endswith(".csv") else 0,
            }
            for p in source_files
        ],
        "watermark": str(watermark),
        "row_counts": {name: int(len(df)) for name, df in tables.items()},
        "contract_version": contract_version,
        "enactment_buffer_days": int(enactment_buffer_days),
        "enactment_buffer_confidence": float(enactment_buffer_confidence),
        "base_lag_days": int(base_lag_days),
        "dataset_quality": dataset_quality,
        # v1 extension: lets verify_manifest prove content identity.
        "table_hashes": {name: table_hash(df, name) for name, df in tables.items()},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Read a manifest and check required fields."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in BUILD_MANIFEST_REQUIRED if k not in data]
    if missing:
        raise SchemaViolation("build_manifest", [f"missing manifest field(s): {missing}"])
    if not _is_hash(str(data.get("data_version", ""))):
        raise SchemaViolation("build_manifest", ["data_version is not a 64-char sha256 hex"])
    return data


def verify_manifest(
    manifest: dict[str, Any],
    tables: Mapping[str, pd.DataFrame],
    *,
    contract_version: str = CONTRACT_VERSION,
) -> ValidationReport:
    """Verify data_version, per-table hashes and row counts against live tables."""
    report = ValidationReport("build_manifest")
    expected = compute_data_version(tables, contract_version=contract_version)
    tdv = manifest.get("table_data_version")
    if tdv is not None:
        if tdv != expected:
            report.error(
                f"table_data_version mismatch: manifest={tdv!r} recomputed={expected!r}"
            )
    elif manifest.get("data_version") != expected:
        report.error(f"data_version mismatch: manifest={manifest.get('data_version')!r} recomputed={expected!r}")
    if manifest.get("contract_version") != contract_version:
        report.error(
            f"contract_version mismatch: manifest={manifest.get('contract_version')!r} "
            f"expected={contract_version!r}"
        )
    counts = manifest.get("row_counts", {})
    for name, df in tables.items():
        if name in counts and int(counts[name]) != len(df):
            report.error(f"row_counts[{name!r}]={counts[name]} but live table has {len(df)} rows")
    hashes = manifest.get("table_hashes", {})
    for name, df in tables.items():
        if name in hashes and hashes[name] != table_hash(df, name):
            report.error(f"table_hashes[{name!r}] no longer matches live table")
    return report.raise_if_invalid() if False else report


__all__ = [
    "CONTRACT_VERSION", "DEFAULT_TZ", "VERSIONING_DIR", "REPORTS_DIR",
    "CHANGE_CLASSES", "DATE_PRECISIONS", "PATCH_SOURCES", "PATCH_SCOPES",
    "FIRST_SEEN_SOURCES", "INDEPENDENT_FIRST_SEEN_SOURCES", "FIRST_SEEN_STATUSES",
    "DATASET_QUALITIES", "DEFAULT_DATASET_QUALITY",
    "DEFAULT_MIN_FIRST_SEEN_CONFIDENCE",
    "BP_RULE_UNSUPPORTED", "UNSUPPORTED_BAN_COUNTS", "SUPPORTED_SEQUENCE_TEMPLATES",
    "SEVERITY_MIN", "SEVERITY_MAX", "TABLE_NAMES", "TABLES", "COLUMNS", "DTYPES",
    "PRIMARY_KEYS", "DATE_COLUMNS", "DATETIME_COLUMNS", "LIST_COLUMNS",
    "DICT_COLUMNS", "BUILD_MANIFEST_REQUIRED", "Column",
    "SchemaViolation", "RevisionAmbiguityError", "ValidationReport",
    "coerce_date", "ensure_ts", "to_shanghai_date", "quarantine_mask",
    "validate_table", "validate_columns", "validate_hero_registry",
    "validate_patch_events", "validate_hero_revision", "validate_tournament_patch",
    "validate_bp_decision_asof", "validate_references",
    "read_table", "write_table", "append_table", "table_hash",
    "compute_data_version", "write_manifest", "load_manifest", "verify_manifest",
    "unverified_hero_ids", "quarantined_hero_ids",
    "low_confidence_buffer_decisions", "validate_manifest_alignment",
]
