"""Read-only leakage / integrity audit for a set of ``DecisionTask`` objects.

The audit is deliberately strict: a benchmark whose expert labels are illegal,
whose snapshots are not lagged, whose decision IDs collide or whose split date
ranges overlap cannot support a scientific claim.  It reuses
``kplbp.bench.tasks.validate_tasks`` as a cross-check and reports the raw
violating IDs alongside the machine-readable counts.

Two validity signals are reported but do **not** flip the verdict, because
they are documented V1 limitations rather than integrity failures:

* ``stale_hero_rate`` -- fraction of decisions touching a hero reworked after
  the game date, per split;
* ``meta_rate_asof_leak`` -- ``heroes.parquet`` pick/ban rates span the whole
  corpus, so any method using them as as-of features has optimistic
  information.  Pass ``bundle.validity_audit`` to read the recorded value;
  otherwise the conservative default (``True``) is reported.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from types import SimpleNamespace
from typing import Any, Sequence

from kplbp.data.hero_reworks import load_valid_from
from kplbp.bench.tasks import DEFAULT_SPLIT_WINDOWS, validate_tasks
from research.datasets.validity import stale_hero_ids

_DEFAULT_META_NOTE = (
    "heroes.parquet pick/ban rates span the whole corpus; experiments using them "
    "as as-of features need a lagged table (TODO: V2) or must be labelled leaked"
)


def _task_row(task: Any) -> SimpleNamespace:
    """Project a decision's draft state into the row shape stale_hero_ids wants."""
    state = task.state
    return SimpleNamespace(
        date=str(task.as_of_date)[:10],
        picks_blue=list(getattr(state, "blue_picks", [])),
        picks_red=list(getattr(state, "red_picks", [])),
        bans_blue=list(getattr(state, "blue_bans", [])),
        bans_red=list(getattr(state, "red_bans", [])),
    )


def _stale_rates(
    task_list: Sequence[Any],
    validity_audit: dict[str, Any] | None,
    tier: str,
) -> tuple[dict[str, float], str]:
    """Per-split stale-hero rates, either from the recorded audit or tasks."""
    if validity_audit is not None and "by_split" in validity_audit:
        rates = {
            str(name): float(block.get("stale_rate", float("nan")))
            for name, block in validity_audit["by_split"].items()
        }
        return rates, "validity_audit_games"
    valid_from = load_valid_from(tier)
    flags: dict[str, list[int]] = defaultdict(list)
    for task in task_list:
        stale = stale_hero_ids(_task_row(task), valid_from)
        flags[str(task.spec.split)].append(1 if stale else 0)
    return {
        name: float(sum(values)) / float(len(values)) if values else float("nan")
        for name, values in flags.items()
    }, "task_states"


def audit_leakage(
    tasks: Sequence[Any],
    *,
    validity_audit: dict[str, Any] | None = None,
    tier: str = "tier_b",
) -> dict[str, Any]:
    """Check snapshot lag, expert legality, ID uniqueness and split separation.

    Returns a dict with counts (``snapshot_lag_violations``,
    ``illegal_expert_violations``, ``duplicate_decision_ids``,
    ``split_date_overlaps``), the fraction of legal expert labels
    (``expert_label_coverage``) and an overall ``verdict`` of ``"pass"`` or
    ``"fail"``.  Extra ``*_ids`` keys name the offending decisions; validity
    signals are reported separately and never affect the verdict.
    """
    task_list = list(tasks)
    n = len(task_list)
    warnings: list[str] = []

    lag_ids: list[str] = []
    illegal_ids: list[str] = []
    out_of_window: list[str] = []
    ranges: dict[str, list[str]] = {}

    for task in task_list:
        decision_id = str(task.decision_id)
        try:
            lag = int(getattr(task.spec, "snapshot_lag_days", 2))
            as_of = str(task.as_of_date)[:10]
            snapshot = str(task.snapshot_date)[:10]
            days = (date.fromisoformat(as_of) - date.fromisoformat(snapshot)).days
            if days < lag:
                lag_ids.append(decision_id)
        except (TypeError, ValueError):
            lag_ids.append(decision_id)

        mask = task.legal_mask
        if not (0 <= int(task.expert_index) < len(mask)) or not bool(mask[task.expert_index]):
            illegal_ids.append(decision_id)

        split = str(task.spec.split)
        day = str(task.as_of_date)[:10]
        if split not in ranges:
            ranges[split] = [day, day]
        else:
            ranges[split][0] = min(ranges[split][0], day)
            ranges[split][1] = max(ranges[split][1], day)
        lo, hi = DEFAULT_SPLIT_WINDOWS.get(split, (None, None))
        if (lo is not None and day < lo) or (hi is not None and day >= hi):
            out_of_window.append(decision_id)

    counts = Counter(str(t.decision_id) for t in task_list)
    duplicate_values = sorted(k for k, v in counts.items() if v > 1)
    duplicate_decision_ids = n - len(counts)

    split_names = sorted(ranges)
    overlapping_pairs: list[str] = []
    for i, left in enumerate(split_names):
        for right in split_names[i + 1 :]:
            if ranges[left][0] <= ranges[right][1] and ranges[right][0] <= ranges[left][1]:
                overlapping_pairs.append(f"{left}|{right}")
    split_date_overlaps = len(overlapping_pairs) + len(out_of_window)

    validate_problems = validate_tasks(task_list)
    if validate_problems and not (lag_ids or illegal_ids):
        warnings.extend(validate_problems)

    stale_rates, stale_basis = _stale_rates(task_list, validity_audit, tier)
    if validity_audit is not None:
        meta_leak = bool(validity_audit.get("meta_rate_asof_leak", True))
        meta_note = str(validity_audit.get("meta_rate_note", _DEFAULT_META_NOTE))
    else:
        meta_leak = True
        meta_note = _DEFAULT_META_NOTE
    if meta_leak:
        warnings.append(f"meta_rate_asof_leak: {meta_note} (documented V1 limitation)")
    if n == 0:
        warnings.append("no tasks to audit")

    verdict = "pass" if (
        n > 0
        and not lag_ids
        and not illegal_ids
        and duplicate_decision_ids == 0
        and split_date_overlaps == 0
    ) else "fail"

    return {
        "n": n,
        "snapshot_lag_violations": len(lag_ids),
        "illegal_expert_violations": len(illegal_ids),
        "expert_label_coverage": float((n - len(illegal_ids)) / n) if n else 0.0,
        "duplicate_decision_ids": duplicate_decision_ids,
        "split_date_overlaps": split_date_overlaps,
        "verdict": verdict,
        "stale_hero_rate": stale_rates,
        "stale_hero_rate_basis": stale_basis,
        "meta_rate_asof_leak": meta_leak,
        "snapshot_lag_violation_ids": lag_ids,
        "illegal_expert_ids": illegal_ids,
        "duplicate_id_values": duplicate_values,
        "out_of_window_ids": out_of_window,
        "split_ranges": {k: tuple(v) for k, v in sorted(ranges.items())},
        "overlapping_split_pairs": overlapping_pairs,
        "validate_problems": validate_problems,
        "warnings": warnings,
    }
