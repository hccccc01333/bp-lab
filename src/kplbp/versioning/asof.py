"""As-of (point-in-time) revision resolution for the rolling version contract.

Core semantics (shared with ``schema.py`` and the eval protocol)
---------------------------------------------------------------
``valid_from <= (at - lag_days - enactment_buffer_days) < valid_to``

* ``lag_days``           : audit/placebo shift of the *query* instant.  Default
                           **0** (mathematically neutral).  Positive values move
                           the query into the past; ``+1/+3/+7`` are placebos
                           relative to the base configuration.
* ``enactment_buffer_days``: separate, explicit buffer between the announced
                           patch date (e.g. camp ``modifyTime``) and the date
                           the version was actually adopted on the KPL arena.
                           Default **0**, must be ``>= 0``, and is recorded in
                           ``build_manifest.json`` and every decision row.

These two knobs are deliberately **not** merged: a placebo lag is an audit
device, while the enactment buffer is a provenance claim about the world.

The 91m win-rate snapshot leakage (``reports/leak_audit.md``) is handled on the
feature side by ``bp_decision_asof.feature_watermark`` (min 2 days), NOT by
``lag_days``.

Intervals are left-closed / right-open: ``at == valid_from`` matches,
``at == valid_to`` does not; ``valid_to = null`` means +infinity.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .schema import (
    DEFAULT_DATASET_QUALITY,
    DEFAULT_MIN_FIRST_SEEN_CONFIDENCE,
    RevisionAmbiguityError,
    SchemaViolation,
    coerce_date,
    quarantine_mask,
    quarantined_hero_ids,
    to_shanghai_date,
    unverified_hero_ids,
)

PROXY_FIRST_USE_NOTE = (
    "proxy_first_use_date is an UPPER BOUND of the launch date, NOT the launch date; "
    "use for suspected-future-hero auditing only"
)


@dataclass(frozen=True)
class AsOfPoolResult:
    """Structured result of :func:`asof_legal_pool` (``return_details=True``)."""

    legal_hero_ids: list[int] = field(default_factory=list)
    degraded_hero_ids: list[int] = field(default_factory=list)
    first_seen_unverified: bool = False
    suspected_future_hero_ids: list[int] = field(default_factory=list)
    dataset_quality: str = DEFAULT_DATASET_QUALITY


__all__ = [
    "effective_query_point",
    "resolve_revision",
    "resolve_revisions",
    "asof_legal_pool",
    "AsOfPoolResult",
    "suspected_future_heroes",
    "PROXY_FIRST_USE_NOTE",
    "revision_pair_key",
    "revision_pair_keys",
    "to_shanghai_date",
    "quarantine_mask",
    "RevisionAmbiguityError",
]


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #


def _check_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}: {value!r}")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def _is_na(value: Any) -> bool:
    if value is None or value is pd.NaT:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def effective_query_point(
    at: Any, *, lag_days: int = 0, enactment_buffer_days: int = 0
) -> pd.Timestamp:
    """Return the Shanghai-local, tz-naive query instant ``at - lag - buffer``.

    ``at`` accepts ``datetime.date``, ``datetime.datetime`` (tz-aware is
    converted to Asia/Shanghai), ``pd.Timestamp`` or ISO string.  Naive inputs
    are interpreted as Asia/Shanghai local time and normalised to midnight.
    """
    lag = _check_int(lag_days, "lag_days")
    buffer = _check_int(enactment_buffer_days, "enactment_buffer_days", minimum=0)
    base = to_shanghai_date(at, field="at")
    if base is None:
        raise ValueError(f"at must not be null, got {at!r}")
    return base - pd.Timedelta(days=lag + buffer)


def _prepare_revisions(revisions: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray, list[str]]]:
    """Build a sorted per-hero index of ``(starts_ns, ends_ns, revision_ids)``.

    ``ends_ns`` uses ``int64`` max for an open-ended (null ``valid_to``) row.
    """
    required = ("hero_id", "revision_id", "valid_from", "valid_to")
    if not isinstance(revisions, pd.DataFrame):
        raise SchemaViolation(
            "hero_revision", [f"expected DataFrame, got {type(revisions).__name__}"]
        )
    missing = [c for c in required if c not in revisions.columns]
    if missing:
        raise SchemaViolation("hero_revision", [f"missing required column(s): {missing}"])

    work = revisions.loc[:, list(required)].copy()
    work["_start"] = work["valid_from"].map(lambda v: coerce_date(v, field="valid_from"))
    work["_end"] = work["valid_to"].map(lambda v: coerce_date(v, field="valid_to"))
    if work["hero_id"].isna().any():
        bad = work.index[work["hero_id"].isna()].tolist()[:5]
        raise SchemaViolation("hero_revision", [f"null hero_id at rows {bad}"])
    if work["_start"].isna().any():
        bad = work.index[work["_start"].isna()].tolist()[:5]
        raise SchemaViolation("hero_revision", [f"null/invalid valid_from at rows {bad}"])
    if work["revision_id"].isna().any():
        bad = work.index[work["revision_id"].isna()].tolist()[:5]
        raise SchemaViolation("hero_revision", [f"null revision_id at rows {bad}"])

    work = work.sort_values(["hero_id", "_start"], kind="mergesort")
    open_end = np.iinfo(np.int64).max
    index: dict[int, tuple[np.ndarray, np.ndarray, list[str]]] = {}
    for hero_id, group in work.groupby("hero_id", sort=False):
        starts = np.array([ts.value for ts in group["_start"]], dtype=np.int64)
        ends = np.array(
            [open_end if _is_na(ts) else ts.value for ts in group["_end"]],
            dtype=np.int64,
        )
        index[int(hero_id)] = (starts, ends, [str(r) for r in group["revision_id"]])
    return index


def _resolve_indexed(
    hero_id: int, q_ns: int, index: Mapping[int, tuple[np.ndarray, np.ndarray, list[str]]]
) -> str | None:
    entry = index.get(int(hero_id))
    if entry is None:
        return None
    starts, ends, ids = entry
    pos = int(np.searchsorted(starts, q_ns, side="right")) - 1
    if pos < 0:
        return None  # before the hero's first revision
    if q_ns >= ends[pos]:
        return None  # after this interval (right-open boundary)
    if pos > 0 and q_ns < ends[pos - 1]:
        raise RevisionAmbiguityError(
            "hero_revision",
            [
                f"hero {hero_id}: two revisions cover as-of instant "
                f"{pd.Timestamp(q_ns).date()} (intervals overlap); "
                "run schema.validate_hero_revision() to locate the breach"
            ],
        )
    return ids[pos]


# --------------------------------------------------------------------------- #
# Public resolution API
# --------------------------------------------------------------------------- #


def resolve_revision(
    hero_id: int,
    at: Any,
    revisions: pd.DataFrame,
    *,
    lag_days: int = 0,
    enactment_buffer_days: int = 0,
) -> str | None:
    """Resolve the single revision covering ``at`` for one hero.

    Returns ``None`` when the hero has no revision at that instant (unknown,
    not-yet-adopted, or after an open interval's end).  Never guesses.

    Examples
    --------
    >>> revs = pd.DataFrame({
    ...     "hero_id": [1, 1],
    ...     "revision_id": ["r1", "r2"],
    ...     "valid_from": pd.to_datetime(["2024-01-01", "2024-06-01"]),
    ...     "valid_to": pd.to_datetime(["2024-06-01", None]),
    ... })
    >>> resolve_revision(1, "2024-05-31", revs)
    'r1'
    >>> resolve_revision(1, "2024-06-01", revs)
    'r2'
    >>> resolve_revision(1, "2023-12-31", revs) is None
    True
    >>> resolve_revision(1, "2024-01-02", revs, lag_days=3) is None
    True
    """
    q = effective_query_point(
        at, lag_days=lag_days, enactment_buffer_days=enactment_buffer_days
    )
    index = _prepare_revisions(revisions)
    return _resolve_indexed(int(hero_id), q.value, index)


def resolve_revisions(
    hero_ids: Iterable[int],
    at: Any,
    revisions: pd.DataFrame,
    lag_days: int = 0,
    enactment_buffer_days: int = 0,
) -> dict[int, str]:
    """Vectorised batch resolution: ``{hero_id: revision_id}``.

    Only heroes with a resolved revision appear in the result; missing/unknown
    heroes are omitted (never filled with a guessed revision).  Input order is
    preserved and duplicate ids are processed once.  Complexity is
    O(R log R + H log R) via per-hero ``searchsorted``.
    """
    q = effective_query_point(
        at, lag_days=lag_days, enactment_buffer_days=enactment_buffer_days
    )
    index = _prepare_revisions(revisions)
    q_ns = q.value
    out: dict[int, str] = {}
    for hero_id in hero_ids:
        if _is_na(hero_id):
            continue
        try:
            hid = int(hero_id)
        except (TypeError, ValueError):
            continue
        if hid in out:
            continue
        rid = _resolve_indexed(hid, q_ns, index)
        if rid is not None:
            out[hid] = rid
    return out


def asof_legal_pool(
    hero_ids: Iterable[int],
    at: Any,
    registry: pd.DataFrame,
    revisions: pd.DataFrame,
    *,
    lag_days: int = 0,
    enactment_buffer_days: int = 0,
    require_revision: bool = True,
    min_first_seen_confidence: float = DEFAULT_MIN_FIRST_SEEN_CONFIDENCE,
    exclude_unverified: bool = False,
    include_unverified: bool | None = None,  # deprecated alias; use exclude_unverified
    return_details: bool = False,
) -> list[int] | AsOfPoolResult:
    """As-of legal pool with v1.2 three-state first_seen semantics.

    * ``first_seen_status='known'`` : independent launch date; excluded only
      when ``first_seen > q``.
    * ``'unknown'`` (no independent source, but used in matches) : **KEPT** by
      default.  We must not fabricate an exclusion -- doing so with the current
      ingest reality (all launch dates missing) would empty the golden dataset.
      Such heroes are returned in ``degraded_hero_ids`` and flagged
      ``first_seen_unverified=True`` / ``dataset_quality='degraded'``.
    * ``'quarantined'`` (conflicting evidence) : hard-excluded.  A quarantined
      hero leaking into the pool is a hard gate failure.

    ``proxy_first_use_date`` is an UPPER BOUND of the launch date, never the
    launch date itself (see ``PROXY_FIRST_USE_NOTE``).  A pool hero with
    ``q < proxy_first_use_date`` is flagged in ``suspected_future_hero_ids``
    for AUDIT only; it is not silently dropped.

    ``exclude_unverified=True`` is a sensitivity-analysis variant, never the
    default.  ``include_unverified`` is a deprecated inverse alias.

    Returns ``list[int]`` in input order (de-duplicated), or ``AsOfPoolResult``
    when ``return_details=True``.
    """
    if include_unverified is not None:
        exclude_unverified = not bool(include_unverified)
    q = effective_query_point(
        at, lag_days=lag_days, enactment_buffer_days=enactment_buffer_days
    )
    if not isinstance(registry, pd.DataFrame):
        raise SchemaViolation(
            "hero_registry", [f"expected DataFrame, got {type(registry).__name__}"]
        )
    for col in ("hero_id", "first_seen"):
        if col not in registry.columns:
            raise SchemaViolation("hero_registry", [f"missing required column {col!r}"])

    has_status = "first_seen_status" in registry.columns
    has_proxy = "proxy_first_use_date" in registry.columns
    status_series = (
        registry["first_seen_status"]
        if has_status
        else pd.Series(["unknown"] * len(registry), index=registry.index)
    )
    proxy_series = (
        registry["proxy_first_use_date"]
        if has_proxy
        else pd.Series([None] * len(registry), index=registry.index)
    )

    first_seen: dict[int, pd.Timestamp | None] = {}
    status: dict[int, str] = {}
    proxy: dict[int, pd.Timestamp | None] = {}
    for hid, raw_seen, raw_status, raw_proxy in zip(
        registry["hero_id"], registry["first_seen"], status_series, proxy_series
    ):
        if _is_na(hid):
            continue
        h = int(hid)
        first_seen[h] = coerce_date(raw_seen, field="first_seen")
        status[h] = raw_status if isinstance(raw_status, str) and raw_status else "unknown"
        proxy[h] = coerce_date(raw_proxy, field="proxy_first_use_date")

    quarantined = set(quarantined_hero_ids(registry))
    unverified = set(
        unverified_hero_ids(registry, min_confidence=min_first_seen_confidence)
    )
    rev_map = resolve_revisions(
        hero_ids, at, revisions,
        lag_days=lag_days, enactment_buffer_days=enactment_buffer_days,
    )

    legal: list[int] = []
    degraded: list[int] = []
    suspected: list[int] = []
    seen: set[int] = set()
    for hero_id in hero_ids:
        if _is_na(hero_id):
            continue
        try:
            hid = int(hero_id)
        except (TypeError, ValueError):
            continue
        if hid in seen:
            continue
        seen.add(hid)
        if hid in quarantined:
            continue  # hard gate: conflicting evidence never enters the pool

        st = status.get(hid, "unknown")
        launched = first_seen.get(hid)
        if st == "known" and launched is not None and launched > q:
            continue  # genuinely known launch date in the future
        if exclude_unverified and hid in unverified:
            continue  # opt-in sensitivity variant only
        if require_revision and hid not in rev_map:
            continue

        legal.append(hid)
        if hid in unverified:
            degraded.append(hid)
        px = proxy.get(hid)
        if px is not None and q < px:
            suspected.append(hid)  # audit flag; proxy is an upper bound only

    result = AsOfPoolResult(
        legal_hero_ids=legal,
        degraded_hero_ids=degraded,
        first_seen_unverified=bool(degraded),
        suspected_future_hero_ids=suspected,
        dataset_quality="degraded" if degraded else "certified",
    )
    return result if return_details else result.legal_hero_ids


def suspected_future_heroes(
    hero_ids: Iterable[int],
    at: Any,
    registry: pd.DataFrame,
    *,
    lag_days: int = 0,
    enactment_buffer_days: int = 0,
) -> list[int]:
    """Audit-only: pool heroes whose query instant precedes ``proxy_first_use_date``.

    ``proxy_first_use_date`` is an UPPER BOUND of the true launch date
    (``PROXY_FIRST_USE_NOTE``), so a flag is a *suspicion*, not proof of
    lookahead.  Never use this to silently drop a hero.
    """
    q = effective_query_point(
        at, lag_days=lag_days, enactment_buffer_days=enactment_buffer_days
    )
    if "proxy_first_use_date" not in registry.columns:
        return []
    proxy: dict[int, pd.Timestamp | None] = {}
    for hid, raw in zip(registry["hero_id"], registry["proxy_first_use_date"]):
        if not _is_na(hid):
            proxy[int(hid)] = coerce_date(raw, field="proxy_first_use_date")
    out: list[int] = []
    for hero_id in hero_ids:
        if _is_na(hero_id):
            continue
        try:
            h = int(hero_id)
        except (TypeError, ValueError):
            continue
        px = proxy.get(h)
        if px is not None and q < px:
            out.append(h)
    return out


# --------------------------------------------------------------------------- #
# Combo / synergy version key
# --------------------------------------------------------------------------- #


def revision_pair_key(
    hero_a: int, hero_b: int, revision_map: Mapping[str | int, str]
) -> str | None:
    """Canonical combo key: ``"|".join(sorted([revision_a, revision_b]))``.

    The same hero pair in two different revision combinations yields two
    DIFFERENT feature keys; never pool them.  Returns ``None`` when either
    side lacks a resolved revision (do NOT fabricate a placeholder key).
    """
    try:
        a, b = int(hero_a), int(hero_b)
    except (TypeError, ValueError):
        return None
    if a == b:
        return None
    ra = revision_map.get(str(a), revision_map.get(a))
    rb = revision_map.get(str(b), revision_map.get(b))
    if not isinstance(ra, str) or not ra or not isinstance(rb, str) or not rb:
        return None
    return "|".join(sorted((ra, rb)))


def revision_pair_keys(
    hero_ids: Iterable[int], revision_map: Mapping[str | int, str]
) -> dict[tuple[int, int], str | None]:
    """All unordered hero pairs from ``hero_ids`` mapped to combo keys."""
    ids = sorted({int(h) for h in hero_ids if not _is_na(h)})
    return {
        (a, b): revision_pair_key(a, b, revision_map)
        for i, a in enumerate(ids)
        for b in ids[i + 1 :]
    }
