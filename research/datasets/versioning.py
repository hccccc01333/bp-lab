"""Per-hero version-interval audit (finer than the global rework date).

``docs/hero_rework_filter.md`` uses announcement keywords and a single
``last_major_date`` per hero.  This module adds a complementary, audit-only
view built from ``hero_version_changes.parquet`` (1,534 dated hero changes,
including 21 labelled ``升级``) and ``patch_calendar.npz`` (daily patch ids
from 2024-10-01).  It reports how recently the heroes visible in a decision
had changed and how many patches separate them from that decision.

It is deliberately **not** a new filter: the version source is noisier than
the rework ledger.  Its purpose is to let an experiment record say how much
version drift remains after ``rework_tier_b`` filtering.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date as _date, timedelta as _timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from kplbp.paths import PROCESSED_DIR

VERSION_CHANGES = PROCESSED_DIR / "hero_version_changes.parquet"
PATCH_CALENDAR = PROCESSED_DIR / "patch_calendar.npz"
MAJOR_LABEL = "升级"
RECENT_CHANGE_DAYS = 7
#: Conservative rework keywords reused from docs/hero_rework_filter.md tier_b.
MAJOR_CONTENT_RE = re.compile(r"重做|重塑|玩法升级|定位调整")
#: Cosmetic "upgrade" wording that docs/hero_rework_filter.md explicitly excludes.
NON_MAJOR_CONTENT_RE = re.compile(r"品质升级|修复升级")
#: Intervals shorter than this are flagged by audit_version_drift(use_intervals=True).
SHORT_INTERVAL_DAYS = 30


@dataclass
class VersionLedger:
    last_change: dict[int, str] = field(default_factory=dict)
    last_major: dict[int, str] = field(default_factory=dict)
    patch_of_date: dict[str, int] = field(default_factory=dict)
    last_patch: dict[int, int] = field(default_factory=dict)
    #: Full dated change history, needed by patch_aligned_intervals().  A ledger
    #: constructed by hand (as in older tests) may leave this empty.
    changes_by_hero: dict[int, list[dict[str, Any]]] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        changes_path: str | Path = VERSION_CHANGES,
        calendar_path: str | Path = PATCH_CALENDAR,
    ) -> "VersionLedger":
        ledger = cls()
        if Path(changes_path).exists():
            frame = pd.read_parquet(changes_path)
            for row in frame.itertuples(index=False):
                hid, day = int(row.hero_id), str(row.date)[:10]
                ledger.last_change[hid] = max(day, ledger.last_change.get(hid, day))
                if str(getattr(row, "label", "")) == MAJOR_LABEL:
                    ledger.last_major[hid] = max(day, ledger.last_major.get(hid, day))
                record: dict[str, Any] = {
                    "date": day,
                    "label": str(getattr(row, "label", "") or ""),
                    "content": str(getattr(row, "content", "") or ""),
                    "direction": getattr(row, "direction", 0),
                    "version": str(getattr(row, "version", "") or ""),
                    "changes": getattr(row, "changes", 0),
                }
                ledger.changes_by_hero.setdefault(hid, []).append(record)
            for records in ledger.changes_by_hero.values():
                records.sort(key=lambda rec: rec["date"])
        if Path(calendar_path).exists():
            payload = np.load(calendar_path, allow_pickle=False)
            for day, patch in zip(payload["dates"], payload["patch_id"]):
                ledger.patch_of_date[str(day)[:10]] = int(patch)
        for hid, day in ledger.last_change.items():
            patch = ledger.patch_of_date.get(day)
            if patch is not None:
                ledger.last_patch[hid] = patch
        return ledger

    def patch_id(self, day: str) -> int | None:
        return self.patch_of_date.get(str(day)[:10])

    def patch_aligned_intervals(
        self,
        hero_id: int,
        *,
        buffer_days: int = 7,
        major_only: bool = True,
    ) -> list[dict[str, Any]]:
        """Approximate per-hero "effective version" intervals, patch-aligned.

        **Heuristic approximation, not ground truth.** ``hero_version_changes``
        records *announcement* dates, not the date a KPL server actually enabled
        the change. ``buffer_days`` shifts each announcement forward to roughly
        approximate activation; it is a tunable prior, not a fact. Labels are
        noisy (平衡/增强/降温/升级 and empty), and ``patch_id`` is only populated
        inside ``patch_calendar.npz`` coverage (dates outside it yield ``None``).
        Never use these intervals as an authoritative rework verdict; use
        :mod:`research.datasets.validity` for the governed tier decision.

        With ``major_only=True`` (default), a change starts a new interval when
        its label is ``升级`` or its content matches the conservative rework
        keywords (重做/重塑/玩法升级/定位调整); 品质升级/修复升级 wording is
        excluded. Consecutive non-major changes are merged into the current
        interval. With ``major_only=False`` every change date starts an interval.
        Changes sharing a date are collapsed into a single boundary.

        Parameters
        ----------
        hero_id:
            Hero to inspect. Unknown heroes return an empty list.
        buffer_days:
            Non-negative shift from announcement to assumed server activation.
        major_only:
            Whether only major/rework-like changes split intervals.

        Returns
        -------
        list[dict]
            Chronological dicts with ``effective_start`` (YYYY-MM-DD str),
            ``effective_end`` (YYYY-MM-DD str or ``None`` for open-ended),
            ``patch_id`` (int or ``None``), ``label`` (the interval-starting
            change's label) and ``source_change_date`` (pre-buffer announcement
            date of the change that opened the interval).
        """
        if buffer_days < 0:
            raise ValueError(f"buffer_days must be >= 0, got {buffer_days}")
        records = self.changes_by_hero.get(int(hero_id), [])
        if not records:
            return []
        by_date: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            day = str(record["date"])[:10]
            by_date.setdefault(day, []).append(record)

        intervals: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        for day in sorted(by_date):
            day_records = by_date[day]
            is_major = (not major_only) or any(_is_major_change(rec) for rec in day_records)
            start = _shift_date(day, buffer_days)
            if current is None:
                current = _new_interval(start, day, day_records, self.patch_id(start), major_only)
                continue
            if is_major:
                end = _prev_date(start)
                if end < current["effective_start"]:
                    end = current["effective_start"]
                current["effective_end"] = end
                intervals.append(current)
                current = _new_interval(start, day, day_records, self.patch_id(start), major_only)
            # Non-major changes merge silently: the interval keeps its start,
            # label and patch id; only the next major boundary closes it.
        if current is not None:
            intervals.append(current)
        return intervals

    def interval_for(
        self,
        hero_id: int,
        day: str,
        *,
        buffer_days: int = 7,
    ) -> dict[str, Any] | None:
        """Return the interval active on ``day`` under the heuristic above.

        The boundary is inclusive on both ends. A change announced on ``day``
        is *not* yet effective when ``buffer_days > 0``; the previous interval
        remains active until the buffered start date. Returns ``None`` when the
        hero has no recorded history or the day falls outside every interval.
        """
        target = str(day)[:10]
        intervals = self.patch_aligned_intervals(hero_id, buffer_days=buffer_days)
        return _active_interval(intervals, target)


def _shift_date(day: str, buffer_days: int) -> str:
    return (_date.fromisoformat(str(day)[:10]) + _timedelta(days=int(buffer_days))).isoformat()


def _prev_date(day: str) -> str:
    return (_date.fromisoformat(day) - _timedelta(days=1)).isoformat()


def _is_major_change(record: dict[str, Any]) -> bool:
    """Major = 升级 label (minus cosmetic wording) or a rework keyword."""
    label = str(record.get("label", "") or "").strip()
    content = str(record.get("content", "") or "").strip()
    rework = bool(MAJOR_CONTENT_RE.search(content))
    if label == MAJOR_LABEL:
        return rework or not bool(NON_MAJOR_CONTENT_RE.search(content))
    return rework


def _new_interval(
    start: str,
    source_day: str,
    records: list[dict[str, Any]],
    patch_id: int | None,
    major_only: bool,
) -> dict[str, Any]:
    labelled = [
        str(rec.get("label", "") or "").strip()
        for rec in records
        if str(rec.get("label", "") or "").strip()
        and (not major_only or _is_major_change(rec))
    ]
    return {
        "effective_start": start,
        "effective_end": None,
        "patch_id": patch_id,
        "label": labelled[0] if labelled else "",
        "source_change_date": source_day,
    }


def _active_interval(intervals: Sequence[dict[str, Any]], day: str) -> dict[str, Any] | None:
    for interval in intervals:
        end = interval["effective_end"]
        if interval["effective_start"] <= day and (end is None or day <= end):
            return interval
    return None


def _interval_days(interval: dict[str, Any]) -> int:
    """Inclusive length; open-ended intervals are treated as effectively long."""
    end = interval["effective_end"]
    if end is None:
        return 10**9
    start = _date.fromisoformat(interval["effective_start"])
    return (_date.fromisoformat(end) - start).days + 1


def _decision_heroes(task: Any) -> list[int]:
    state = getattr(task, "state", None)
    out: set[int] = set()
    for name in ("blue_picks", "red_picks", "blue_bans", "red_bans"):
        try:
            out.update(int(h) for h in (getattr(state, name, None) or []))
        except (TypeError, ValueError):
            continue
    return sorted(out)


def audit_version_drift(
    tasks: Sequence[Any],
    ledger: VersionLedger | None = None,
    *,
    recent_days: int = RECENT_CHANGE_DAYS,
    use_intervals: bool = True,
    buffer_days: int = 7,
    min_interval_days: int = SHORT_INTERVAL_DAYS,
) -> dict[str, Any]:
    """Summarise residual version drift for a set of ``DecisionTask`` objects.

    Legacy V2 keys (``n_stale_major_slots``, ``n_recent_change_slots``,
    ``per_split.n`` / ``n_stale`` / ``n_recent``, ``mean_patch_distance``, ...)
    are kept unchanged. With ``use_intervals=True`` the report additionally
    counts, per decision, hero slots that fall outside every known heuristic
    interval and slots inside an interval shorter than ``min_interval_days``;
    a hero with no recorded changes counts as "outside any known interval".
    These are audit signals only -- they never change the validity verdict.
    """
    led = ledger or VersionLedger.load()
    all_heroes = {hid for task in tasks for hid in _decision_heroes(task)}
    intervals_by_hero = (
        {hid: led.patch_aligned_intervals(hid, buffer_days=buffer_days) for hid in all_heroes}
        if use_intervals else {}
    )
    by_split: dict[str, dict[str, Any]] = {}
    top_recent: dict[int, int] = {}
    n_stale = n_recent = 0
    n_outside = n_short = n_issue_decisions = 0
    patch_distances: list[int] = []
    per_decision: list[dict[str, Any]] = []
    for task in tasks:
        split = str(getattr(task.spec, "split", "unknown"))
        block = by_split.setdefault(split, {
            "n": 0, "n_stale": 0, "n_recent": 0,
            "n_outside_interval": 0, "n_short_interval": 0, "n_interval_issue": 0,
        })
        block["n"] += 1
        day = str(getattr(task, "as_of_date", ""))[:10]
        heroes = _decision_heroes(task)
        try:
            as_of = _date.fromisoformat(day)
        except ValueError:
            if use_intervals:
                per_decision.append({
                    "decision_id": str(getattr(task, "decision_id", "")),
                    "n_outside_interval": len(heroes), "n_short_interval": 0,
                })
            continue
        patch_now = led.patch_id(day)
        for hid in heroes:
            major = led.last_major.get(hid)
            any_change = led.last_change.get(hid)
            if major:
                delta = (as_of - _date.fromisoformat(major)).days
                if delta < 0:
                    n_stale += 1
                    block["n_stale"] += 1
            if any_change:
                delta_any = (as_of - _date.fromisoformat(any_change)).days
                if 0 <= delta_any <= recent_days:
                    n_recent += 1
                    block["n_recent"] += 1
                    top_recent[hid] = top_recent.get(hid, 0) + 1
                if patch_now is not None and hid in led.last_patch:
                    patch_distances.append(max(0, patch_now - led.last_patch[hid]))
        if use_intervals:
            outside = short = 0
            for hid in heroes:
                interval = _active_interval(intervals_by_hero.get(hid, []), day)
                if interval is None:
                    outside += 1
                elif _interval_days(interval) < min_interval_days:
                    short += 1
            n_outside += outside
            n_short += short
            block["n_outside_interval"] += outside
            block["n_short_interval"] += short
            per_decision.append({
                "decision_id": str(getattr(task, "decision_id", "")),
                "n_outside_interval": outside,
                "n_short_interval": short,
            })
            if outside or short:
                n_issue_decisions += 1
                block["n_interval_issue"] += 1
    n = len(tasks)
    leading = sorted(top_recent.items(), key=lambda kv: -kv[1])[:8]
    return {
        "n_decisions": n,
        "n_stale_major_slots": n_stale,
        "n_recent_change_slots": n_recent,
        "recent_change_days": recent_days,
        "per_split": by_split,
        "top_recently_changed_heroes": [
            {"hero_id": hid, "n_slots": count} for hid, count in leading
        ],
        "mean_patch_distance": (
            float(np.mean(patch_distances)) if patch_distances else float("nan")
        ),
        "note": (
            "audit only: version-change labels include balance/buff/nerf events and are "
            "noisier than the tier_b rework ledger; this does NOT change the validity verdict"
        ),
        # -- V3 additions; the keys above are unchanged for backwards compatibility --
        "use_intervals": bool(use_intervals),
        "interval_buffer_days": int(buffer_days),
        "min_interval_days": int(min_interval_days),
        "n_outside_interval_slots": n_outside,
        "n_short_interval_slots": n_short,
        "n_decisions_with_interval_issue": n_issue_decisions,
        "per_decision": per_decision,
        "interval_note": (
            "intervals are heuristic: announcement date + buffer_days approximates server "
            "activation; heroes with no change history are counted as outside; patch_id is "
            "None outside the patch calendar"
        ),
    }
