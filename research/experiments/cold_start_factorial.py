"""P1 cold-start factorial experiment (pre-registered, dry-run by default).

The five confirmatory arms share task count, optimizer-update count, fixed
chronological batch order, and seeds 42--44.  ``raw_full_extension`` is a sixth,
explicitly descriptive sensitivity arm and never enters a confirmatory contrast.

This module deliberately does not call the generic runner: the runner's A01
baseline fallback is being repaired independently, and this factorial does not
need a fitted A01 reference.  It fits A05 directly on explicitly audited task
lists and evaluates every arm on the identical 2026-11 blind cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from research.experiments.preflight import _ensure_project_src

_ensure_project_src()

from kplbp.paths import HEROES_PARQUET  # noqa: E402
from research.benchmarks import build_benchmark  # noqa: E402
from research.benchmarks.rolling import NOV_BLIND  # noqa: E402
from research.experiments.cold_start_topup import TOPUP_WINDOWS  # noqa: E402
from research.experiments.registry import ExperimentRegistry  # noqa: E402
from research.experiments.runner import _git_provenance  # noqa: E402
from research.methods.deep_learning.transformer import TransformerPolicy  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = PROJECT_ROOT / "reports" / "cold_start_factorial"
DEFAULT_LAUNCH_DATES = PROJECT_ROOT / "data/external/hero_launch_dates/hero_launch_dates.csv"

BASELINE_CUTOFF = "2026-09-01"
EXTENSION_CUTOFF = "2026-10-20"
TEST_WINDOW = ("2026-11-01", "2026-12-01")
SEEDS = (42, 43, 44)
BUDGET = 44_188
RAW_FULL_BUDGET = 47_848
REPLACEMENT_SLOTS = 3_660
BATCH_SIZE = 32
EPOCHS = 8
SAMPLE_SEED = 42
N_BOOT = 2_000
MIN_COLD_DECISIONS = 8
MIN_COLD_SERIES = 8
N_CONTROL_HEROES = 3
MIN_CONTROL_BASELINE_LABELS = 100
LAUNCH_CONFIDENCE_MIN = 0.5

ARM_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "baseline",
        "label": "baseline (all pre-cutoff)",
        "confirmatory": True,
        "description": "All 44,188 pre-2026-09-01 A05 tasks in original V4 order.",
    },
    {
        "name": "recent_only",
        "label": "recent-upweight (duplicate newest; remove oldest)",
        "confirmatory": True,
        "description": (
            "Drop the oldest 3,660 baseline tasks and duplicate the already "
            "present newest 3,660 pre-cutoff tasks once; no independent new "
            "labels are added. Repeats are retained and audited."
        ),
    },
    {
        "name": "cold_only",
        "label": "cold-hero-only",
        "confirmatory": True,
        "description": (
            "Add every extension task labelled by a true cold hero, then drop "
            "the same number c of oldest non-cold baseline tasks."
        ),
    },
    {
        "name": "matched_old_only",
        "label": "matched-old-hero-only",
        "confirmatory": True,
        "description": (
            "Add c old-control extension tasks one-to-one context/date matched "
            "to the cold tasks, then drop c oldest non-control baseline tasks."
        ),
    },
    {
        "name": "full_extension",
        "label": "full-extension (budget-matched)",
        "confirmatory": True,
        "description": (
            "Deterministic year x phase x side stratified sample of the raw "
            "47,848-task extension corpus down to 44,188."
        ),
    },
    {
        "name": "raw_full_extension",
        "label": "raw full-extension (descriptive only)",
        "confirmatory": False,
        "description": (
            "All 47,848 tasks / 11,968 updates. Descriptive sensitivity only; "
            "excluded from confirmatory contrasts and Holm families."
        ),
    },
)

CONTRASTS: tuple[dict[str, str], ...] = (
    {
        "name": "cold_only_minus_matched_old_only",
        "treatment": "cold_only",
        "control": "matched_old_only",
        "role": "primary",
    },
    {
        "name": "recent_only_minus_baseline",
        "treatment": "recent_only",
        "control": "baseline",
        "role": "secondary",
    },
    {
        "name": "full_extension_minus_baseline",
        "treatment": "full_extension",
        "control": "baseline",
        "role": "secondary",
    },
)
METRICS = ("top3", "top1", "nll", "ece")
LOWER_IS_BETTER = frozenset({"nll", "ece"})


def launch_dates_provenance(
    path: str | Path = DEFAULT_LAUNCH_DATES,
    *,
    cutoff: str = BASELINE_CUTOFF,
) -> dict[str, str]:
    """Hash the exact independent launch-date evidence used for cohort definition."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"launch-date evidence not found: {source}")
    return {
        "path": str(source),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "as_of_date": str(NOV_BLIND.as_of_dates["test"]),
        "baseline_cutoff_exclusive": str(cutoff),
    }


@dataclass(frozen=True)
class ArmPlan:
    """One materialised arm plus its reproducibility audit."""

    name: str
    tasks: Sequence[Any]
    audit: dict[str, Any]


def _task_hero_id(task: Any) -> int:
    value = getattr(task, "expert_hero_id", None)
    if value is not None:
        return int(value)
    ids = getattr(task.state.hero_table, "hero_ids", ())
    return int(ids[int(task.expert_index)])


def _task_day(task: Any) -> str:
    return str(task.as_of_date)[:10]


def _order_hash(tasks: Sequence[Any]) -> str:
    text = "\n".join(str(task.decision_id) for task in tasks)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _repeat_audit(tasks: Sequence[Any]) -> dict[str, Any]:
    counts = Counter(str(task.decision_id) for task in tasks)
    repeated = {key: int(value) for key, value in sorted(counts.items()) if value > 1}
    return {
        "n_tasks": int(len(tasks)),
        "n_unique_decisions": int(len(counts)),
        "n_repeated_slots": int(len(tasks) - len(counts)),
        "max_multiplicity": int(max(counts.values(), default=0)),
        "multiplicity_histogram": {
            str(k): int(v) for k, v in sorted(Counter(counts.values()).items())
        },
        "repeated_decision_ids": repeated,
    }


def _budget_audit(tasks: Sequence[Any], *, batch_size: int, epochs: int) -> dict[str, Any]:
    n = int(len(tasks))
    batches = math.ceil(n / batch_size)
    return {
        "n_tasks": n,
        "batch_size": int(batch_size),
        "epochs": int(epochs),
        "batches_per_epoch": int(batches),
        "actual_updates_including_tail": int(batches * epochs),
        "full_updates_floor_ignoring_tail": int((n // batch_size) * epochs),
        "tail_batch_size": int(n % batch_size or batch_size),
        "order_policy": "canonical full-corpus index; stable; shuffle_train=False",
        "order_sha256": _order_hash(tasks),
        "first_date": min((_task_day(t) for t in tasks), default=None),
        "last_date": max((_task_day(t) for t in tasks), default=None),
    }


def load_cold_heroes(
    hero_ids: Sequence[int],
    cutoff: str,
    launch_dates_path: str | Path = DEFAULT_LAUNCH_DATES,
    *,
    min_confidence: float = LAUNCH_CONFIDENCE_MIN,
) -> tuple[tuple[int, ...], list[dict[str, Any]]]:
    """Apply the pre-registered *true cold* definition.

    A hero is cold only when it is in the current action space and has an
    independent day-precision launch date with confidence >= 0.5 that is
    **strictly later** than the baseline cutoff.  Missing dates, proxy first-use
    dates, ``first_year`` and dates equal to the cutoff never qualify.
    """

    path = Path(launch_dates_path)
    if not path.is_file():
        raise FileNotFoundError(f"launch-date evidence not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = {"hero_id", "launch_date", "date_precision", "source", "confidence"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing launch-date columns {sorted(missing)}")
    pool = {int(h) for h in hero_ids}
    frame["hero_id"] = pd.to_numeric(frame["hero_id"], errors="coerce")
    frame["confidence"] = pd.to_numeric(frame["confidence"], errors="coerce")
    frame["launch_date_parsed"] = pd.to_datetime(frame["launch_date"], errors="coerce")
    cutoff_ts = pd.Timestamp(cutoff)
    proxy_sources = {"proxy_first_use", "games_first_use", "heroes_first_year", "first_year"}
    mask = (
        frame["hero_id"].isin(pool)
        & frame["launch_date_parsed"].notna()
        & (frame["launch_date_parsed"] > cutoff_ts)
        & (frame["date_precision"].astype(str).str.lower() == "day")
        & (frame["confidence"] >= float(min_confidence))
        & ~frame["source"].astype(str).str.lower().isin(proxy_sources)
    )
    rows = frame.loc[mask].sort_values(["launch_date_parsed", "hero_id"], kind="stable")
    records = [
        {
            "hero_id": int(row.hero_id),
            "hero_name": str(getattr(row, "hero_name", "")),
            "launch_date": row.launch_date_parsed.date().isoformat(),
            "date_precision": str(row.date_precision),
            "source": str(row.source),
            "source_url": str(getattr(row, "source_url", "")),
            "confidence": float(row.confidence),
        }
        for row in rows.itertuples(index=False)
    ]
    return tuple(sorted({row["hero_id"] for row in records})), records


def select_control_heroes(
    cold_ids: Sequence[int],
    baseline_tasks: Sequence[Any],
    extension_tasks: Sequence[Any],
    *,
    cutoff: str,
    heroes_path: str | Path = HEROES_PARQUET,
    launch_dates_path: str | Path = DEFAULT_LAUNCH_DATES,
    n_controls: int = N_CONTROL_HEROES,
    min_baseline_labels: int = MIN_CONTROL_BASELINE_LABELS,
) -> tuple[tuple[int, ...], list[dict[str, Any]]]:
    """Select old controls using training-only role and label-count signals.

    For each cold hero, eligible controls have the same role, a verified launch
    date on/before the cutoff, at least 100 baseline expert labels, and at least
    one extension expert label.  Rank by absolute log1p extension-count distance,
    then descending baseline support, then hero id.  No cohort outcome is read.
    """

    heroes = pd.read_parquet(heroes_path)
    role_by_id = {int(row.hero_id): str(row.role) for row in heroes.itertuples(index=False)}
    name_by_id = {int(row.hero_id): str(row.hero_name) for row in heroes.itertuples(index=False)}
    launches = pd.read_csv(launch_dates_path, encoding="utf-8-sig")
    launches["hero_id"] = pd.to_numeric(launches["hero_id"], errors="coerce")
    launches["confidence"] = pd.to_numeric(launches["confidence"], errors="coerce")
    launches["launch_date_parsed"] = pd.to_datetime(launches["launch_date"], errors="coerce")
    old: dict[int, dict[str, Any]] = {}
    for row in launches.itertuples(index=False):
        hid = int(row.hero_id) if pd.notna(row.hero_id) else -1
        if (
            hid in role_by_id
            and pd.notna(row.launch_date_parsed)
            and row.launch_date_parsed <= pd.Timestamp(cutoff)
            and pd.notna(row.confidence)
            and float(row.confidence) >= LAUNCH_CONFIDENCE_MIN
            and str(row.date_precision).lower() == "day"
        ):
            old[hid] = {
                "launch_date": row.launch_date_parsed.date().isoformat(),
                "confidence": float(row.confidence),
            }

    base_counts = Counter(_task_hero_id(task) for task in baseline_tasks)
    ext_counts = Counter(_task_hero_id(task) for task in extension_tasks)
    chosen: set[int] = set()
    audit: list[dict[str, Any]] = []
    for cold_id in sorted(int(h) for h in cold_ids):
        role = role_by_id.get(cold_id)
        if role is None:
            raise ValueError(f"cold hero {cold_id} is absent from the action space")
        target = ext_counts.get(cold_id, 0)
        candidates = []
        for hid, meta in old.items():
            if hid in cold_ids or role_by_id.get(hid) != role:
                continue
            n_base = int(base_counts.get(hid, 0))
            n_ext = int(ext_counts.get(hid, 0))
            if n_base < min_baseline_labels or n_ext < 1:
                continue
            distance = abs(math.log1p(n_ext) - math.log1p(target))
            candidates.append((distance, -n_base, hid, n_base, n_ext, meta))
        candidates.sort(key=lambda item: item[:3])
        if len(candidates) < n_controls:
            raise ValueError(
                f"cold hero {cold_id}: only {len(candidates)} eligible old controls; "
                f"need {n_controls}"
            )
        selected = candidates[:n_controls]
        chosen.update(int(item[2]) for item in selected)
        audit.append(
            {
                "cold_hero_id": int(cold_id),
                "role": role,
                "cold_extension_labels": int(target),
                "controls": [
                    {
                        "hero_id": int(item[2]),
                        "hero_name": name_by_id.get(int(item[2]), ""),
                        "role": role,
                        "launch_date": item[5]["launch_date"],
                        "launch_confidence": item[5]["confidence"],
                        "baseline_labels": int(item[3]),
                        "extension_labels": int(item[4]),
                        "log_extension_count_distance": float(item[0]),
                    }
                    for item in selected
                ],
            }
        )
    return tuple(sorted(chosen)), audit


def _context_key(task: Any) -> tuple[Any, ...]:
    return (
        str(task.phase),
        str(task.side),
        int(getattr(task, "game_index", 0)),
        int(getattr(task, "hand_index", 0)),
        int(getattr(task, "bo", 0)),
        int(getattr(task, "ban_count", 0)),
    )


def match_old_tasks(
    cold_tasks: Sequence[Any],
    control_ids: Sequence[int],
    extension_tasks: Sequence[Any],
) -> tuple[list[Any], list[dict[str, Any]]]:
    """One-to-one minimum-cost context/date match with no replacement."""

    candidates = [task for task in extension_tasks if _task_hero_id(task) in set(control_ids)]
    if len(candidates) < len(cold_tasks):
        raise ValueError(
            f"only {len(candidates)} old-control extension tasks for {len(cold_tasks)} cold tasks"
        )
    if not cold_tasks:
        return [], []
    cost = np.empty((len(cold_tasks), len(candidates)), dtype=np.float64)
    cold_dates = [date.fromisoformat(_task_day(task)) for task in cold_tasks]
    candidate_dates = [date.fromisoformat(_task_day(task)) for task in candidates]
    for i, task in enumerate(cold_tasks):
        key = _context_key(task)
        for j, candidate in enumerate(candidates):
            mismatches = sum(a != b for a, b in zip(key, _context_key(candidate)))
            cost[i, j] = 1_000.0 * mismatches + abs((cold_dates[i] - candidate_dates[j]).days)
            cost[i, j] += j * 1e-9  # deterministic tie-break, no scientific weight
    from scipy.optimize import linear_sum_assignment

    rows, cols = linear_sum_assignment(cost)
    assignment = sorted(zip(rows.tolist(), cols.tolist()), key=lambda pair: pair[0])
    selected: list[Any] = []
    audit: list[dict[str, Any]] = []
    for i, j in assignment:
        cold, old_task = cold_tasks[i], candidates[j]
        selected.append(old_task)
        audit.append(
            {
                "cold_decision_id": str(cold.decision_id),
                "old_decision_id": str(old_task.decision_id),
                "cold_hero_id": _task_hero_id(cold),
                "old_hero_id": _task_hero_id(old_task),
                "cold_date": _task_day(cold),
                "old_date": _task_day(old_task),
                "date_gap_days": abs((cold_dates[i] - candidate_dates[j]).days),
                "context_mismatches": int(
                    sum(a != b for a, b in zip(_context_key(cold), _context_key(old_task)))
                ),
                "cost": float(cost[i, j]),
            }
        )
    return selected, audit


def _canonical(tasks: Iterable[Any], order: Mapping[str, int]) -> list[Any]:
    fallback = len(order) + 1
    return sorted(
        tasks,
        key=lambda task: (
            order.get(str(task.decision_id), fallback),
            _task_day(task),
            str(task.decision_id),
        ),
    )


def stratified_sample(
    tasks: Sequence[Any],
    n: int,
    *,
    seed: int = SAMPLE_SEED,
    order: Mapping[str, int] | None = None,
) -> list[Any]:
    """Exact-size deterministic sample stratified by year x phase x side."""

    items = list(tasks)
    if n < 1:
        raise ValueError("sample size must be positive")
    if n >= len(items):
        return _canonical(items, order or {}) if order else list(items)
    groups: dict[tuple[str, str, str], list[Any]] = defaultdict(list)
    for task in items:
        groups[(_task_day(task)[:4], str(task.phase), str(task.side))].append(task)
    keys = sorted(groups)
    if n < len(keys):
        raise ValueError(f"cannot allocate {n} samples across {len(keys)} non-empty strata")
    sizes = {key: len(groups[key]) for key in keys}
    quota = {key: 1 for key in keys}
    remaining = n - len(keys)
    while remaining:
        capacity = {key: sizes[key] - quota[key] for key in keys}
        total_capacity = sum(capacity.values())
        if total_capacity <= 0:
            raise ValueError("requested sample exceeds population")
        weights = {key: capacity[key] / total_capacity for key in keys}
        raw = {key: remaining * weights[key] for key in keys}
        add = {key: min(capacity[key], int(math.floor(raw[key]))) for key in keys}
        for key in keys:
            quota[key] += add[key]
        leftover = remaining - sum(add.values())
        ranked = sorted(
            keys,
            key=lambda key: (-(raw[key] - math.floor(raw[key])), key),
        )
        for key in ranked:
            if leftover <= 0:
                break
            if quota[key] < sizes[key]:
                quota[key] += 1
                leftover -= 1
        if leftover:
            raise RuntimeError("stratified allocation did not converge")
        remaining = 0
    rng = np.random.default_rng(seed)
    chosen: list[Any] = []
    for key in keys:
        population = sorted(groups[key], key=lambda task: str(task.decision_id))
        idx = np.sort(rng.choice(len(population), size=quota[key], replace=False))
        chosen.extend(population[int(i)] for i in idx)
    return _canonical(chosen, order or {}) if order else chosen


def build_arms(
    baseline_tasks: Sequence[Any],
    full_tasks: Sequence[Any],
    cold_ids: Sequence[int],
    control_ids: Sequence[int],
    *,
    budget: int = BUDGET,
    replacement_slots: int = REPLACEMENT_SLOTS,
    sample_seed: int = SAMPLE_SEED,
    batch_size: int = BATCH_SIZE,
    epochs: int = EPOCHS,
    include_raw_full: bool = True,
) -> tuple[dict[str, ArmPlan], dict[str, Any]]:
    """Materialise all arms and prove the shared budget/update contract."""

    baseline = list(baseline_tasks)
    full = list(full_tasks)
    if budget < 1 or batch_size < 1 or epochs < 1:
        raise ValueError("budget, batch_size and epochs must be positive")
    if epochs > 12:
        raise ValueError("TransformerPolicy caps epochs at 12; refusing a silent budget mismatch")
    if len({str(task.decision_id) for task in full}) != len(full):
        raise ValueError("full training corpus contains duplicate decision ids")
    if any(_task_day(task) >= BASELINE_CUTOFF for task in baseline):
        raise ValueError("baseline contains a task on/after the cutoff")
    if len(baseline) < budget:
        raise ValueError(f"baseline has {len(baseline)} tasks; budget is {budget}")
    if budget == BUDGET and len(baseline) != BUDGET:
        raise ValueError(
            f"pre-registered baseline budget drift: expected {BUDGET}, got {len(baseline)}"
        )
    if (
        budget == BUDGET
        and replacement_slots == REPLACEMENT_SLOTS
        and len(full) != RAW_FULL_BUDGET
    ):
        raise ValueError(
            f"pre-registered raw-full drift: expected {RAW_FULL_BUDGET}, got {len(full)}"
        )
    if replacement_slots < 1 or replacement_slots > budget:
        raise ValueError("replacement_slots must be in [1, budget]")

    full_by_id = {str(task.decision_id): task for task in full}
    for task in baseline:
        other = full_by_id.get(str(task.decision_id))
        if other is None or _task_hero_id(other) != _task_hero_id(task):
            raise ValueError(f"baseline task missing/changed in full corpus: {task.decision_id}")
    baseline_ids = {str(task.decision_id) for task in baseline}
    extension = [task for task in full if str(task.decision_id) not in baseline_ids]
    if any(
        _task_day(task) < BASELINE_CUTOFF or _task_day(task) >= EXTENSION_CUTOFF
        for task in extension
    ):
        raise ValueError("extension tasks fall outside [baseline cutoff, extension cutoff)")
    order = {str(task.decision_id): i for i, task in enumerate(full)}
    baseline_positions = [order[str(task.decision_id)] for task in baseline]
    if baseline_positions != sorted(baseline_positions):
        raise ValueError("baseline task order is not the original full-corpus prefix order")
    pool = stratified_sample(baseline, budget, seed=sample_seed, order=order)
    cold_extension = [task for task in extension if _task_hero_id(task) in set(cold_ids)]
    c = len(cold_extension)
    if c < 1:
        raise ValueError("no extension labels for the pre-registered cold cohort")
    if c > budget:
        raise ValueError(f"cold extension count {c} exceeds budget {budget}")
    matched_extension, match_audit = match_old_tasks(cold_extension, control_ids, extension)

    recent = _canonical(pool[replacement_slots:] + pool[-replacement_slots:], order)
    cold_non_target = [task for task in pool if _task_hero_id(task) not in set(cold_ids)]
    if len(cold_non_target) < c:
        raise ValueError("not enough non-cold baseline tasks to crop")
    cold_target = [task for task in pool if _task_hero_id(task) in set(cold_ids)]
    cold = _canonical(cold_non_target[c:] + cold_target + cold_extension, order)
    old_non_target = [task for task in pool if _task_hero_id(task) not in set(control_ids)]
    if len(old_non_target) < c:
        raise ValueError("not enough non-control baseline tasks to crop")
    old_target = [task for task in pool if _task_hero_id(task) in set(control_ids)]
    matched_old = _canonical(old_non_target[c:] + old_target + matched_extension, order)
    full_matched = stratified_sample(full, budget, seed=sample_seed, order=order)

    task_lists: dict[str, list[Any]] = {
        "baseline": pool,
        "recent_only": recent,
        "cold_only": cold,
        "matched_old_only": matched_old,
        "full_extension": full_matched,
    }
    if include_raw_full:
        task_lists["raw_full_extension"] = full

    plans: dict[str, ArmPlan] = {}
    for spec in ARM_SPECS:
        name = str(spec["name"])
        if name not in task_lists:
            continue
        tasks = task_lists[name]
        expected = len(full) if name == "raw_full_extension" else budget
        if len(tasks) != expected:
            raise AssertionError(f"{name}: expected {expected} tasks, got {len(tasks)}")
        audit = _budget_audit(tasks, batch_size=batch_size, epochs=epochs)
        audit.update(
            {
                "arm": name,
                "confirmatory": bool(spec["confirmatory"]),
                "repeat": _repeat_audit(tasks),
                "cold_label_count": sum(_task_hero_id(task) in set(cold_ids) for task in tasks),
                "control_label_count": sum(
                    _task_hero_id(task) in set(control_ids) for task in tasks
                ),
            }
        )
        if name in {"cold_only", "matched_old_only"}:
            audit["cropped_oldest_non_target_tasks"] = int(c)
        if name == "recent_only":
            audit["replacement_slots"] = int(replacement_slots)
        if name == "full_extension":
            audit["sample_seed"] = int(sample_seed)
            audit["strata"] = ["year", "phase", "side"]
        plans[name] = ArmPlan(name=name, tasks=tasks, audit=audit)

    confirmatory = [plan for plan in plans.values() if plan.audit["confirmatory"]]
    update_values = {
        plan.audit["actual_updates_including_tail"] for plan in confirmatory
    }
    if len(update_values) != 1:
        raise AssertionError(f"confirmatory update budgets differ: {sorted(update_values)}")
    if any(len(plan.tasks) != budget for plan in confirmatory):
        raise AssertionError("confirmatory task budgets differ")

    design_audit = {
        "budget": int(budget),
        "baseline_raw_tasks": int(len(baseline)),
        "full_raw_tasks": int(len(full)),
        "extension_tasks": int(len(extension)),
        "replacement_slots": int(replacement_slots),
        "cold_hero_ids": [int(h) for h in cold_ids],
        "control_hero_ids": [int(h) for h in control_ids],
        "cold_extension_labels_c": int(c),
        "matched_old_extension_labels": int(len(matched_extension)),
        "match_audit": match_audit,
        "match_summary": {
            "n_pairs": int(len(match_audit)),
            "n_exact_context": sum(row["context_mismatches"] == 0 for row in match_audit),
            "mean_date_gap_days": float(
                np.mean([row["date_gap_days"] for row in match_audit])
            ) if match_audit else None,
            "max_date_gap_days": max((row["date_gap_days"] for row in match_audit), default=None),
        },
        "shared_actual_updates_including_tail": int(next(iter(update_values))),
        "shared_full_updates_floor_ignoring_tail": int((budget // batch_size) * epochs),
        "arms": {name: plan.audit for name, plan in plans.items()},
    }
    return plans, design_audit


def build_bundles(*, seed: int = 42) -> tuple[Any, Any]:
    """Build baseline and extension bundles once; task construction is seed-free."""

    common = dict(
        split="test",
        as_of_date=NOV_BLIND.as_of_dates["test"],
        seed=seed,
        synthetic=False,
        validity="rework_tier_b",
        meta_rate_mode="asof_full",
        eval_games_path=NOV_BLIND.eval_games_path,
        rolling_origin="NOV_BLIND",
        blind_test=True,
    )
    baseline = build_benchmark(split_windows=dict(NOV_BLIND.split_windows), **common)
    full = build_benchmark(split_windows=dict(TOPUP_WINDOWS), **common)
    return baseline, full


def cohort_frame(baseline: Any, full: Any, cold_ids: Sequence[int]) -> pd.DataFrame:
    """Freeze and validate the single 2026-11 blind cohort."""

    base_tasks = list(baseline.test)
    full_tasks = list(full.test)
    base_ids = [str(task.decision_id) for task in base_tasks]
    full_ids = [str(task.decision_id) for task in full_tasks]
    if base_ids != full_ids:
        raise ValueError("baseline and full-extension blind cohorts differ in order/content")
    if len(set(base_ids)) != len(base_ids):
        raise ValueError("blind cohort contains duplicate decision ids")
    rows = []
    cold_set = {int(h) for h in cold_ids}
    for task in base_tasks:
        day = _task_day(task)
        if not (TEST_WINDOW[0] <= day < TEST_WINDOW[1]):
            raise ValueError(f"blind task outside 2026-11: {task.decision_id} ({day})")
        hero_id = _task_hero_id(task)
        rows.append(
            {
                "decision_id": str(task.decision_id),
                "series_id": str(task.series_id),
                "league_id": str(task.league_id),
                "phase": str(task.phase),
                "side": str(task.side),
                "as_of_date": day,
                "expert_hero_id": int(hero_id),
                "is_cold": int(hero_id in cold_set),
            }
        )
    frame = pd.DataFrame(rows)
    text = "\n".join(
        f"{row.decision_id}|{row.series_id}|{row.expert_hero_id}" for row in frame.itertuples(index=False)
    )
    frame.attrs["cohort_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return frame


def make_config(
    arm: str,
    seed: int,
    *,
    budget: int,
    epochs: int,
    batch_size: int,
) -> dict[str, Any]:
    """Resolve V4 A05 hyperparameters without modifying registry files."""

    cfg = deepcopy(ExperimentRegistry().get("A05"))
    cfg.update(
        {
            "factorial_arm": arm,
            "seed": int(seed),
            "max_train_tasks": int(budget),
            "baseline": "uniform_legal",
            "as_of_date": NOV_BLIND.as_of_dates["test"],
            "eval_games_path": NOV_BLIND.eval_games_path,
            "blind_test": True,
            "meta_rate_mode": "asof_full",
            "rolling_origin": "NOV_BLIND",
            "split_windows": {k: tuple(v) for k, v in TOPUP_WINDOWS.items()},
        }
    )
    cfg["hyperparams"].update(
        {
            "d_model": 32,
            "n_layers": 1,
            "nhead": 2,
            "max_len": 12,
            "epochs": int(epochs),
            "lr": 0.001,
            "batch_size": int(batch_size),
            "shuffle_train": False,
            "early_stopping": False,
        }
    )
    return cfg


def fit_and_archive(
    plan: ArmPlan,
    seed: int,
    *,
    out_dir: Path,
    val_tasks: Sequence[Any],
    test_tasks: Sequence[Any],
    batch_size: int,
    epochs: int,
    git_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Fit one A05 arm and archive predictions plus full budget provenance."""

    cfg = make_config(
        plan.name,
        seed,
        budget=len(plan.tasks),
        epochs=epochs,
        batch_size=batch_size,
    )
    policy = TransformerPolicy(**cfg["hyperparams"], seed=seed)
    policy.fit(list(plan.tasks), list(val_tasks))
    predictions = [policy.predict(task) for task in test_tasks]
    record_dir = Path(out_dir) / "arms" / plan.name / f"seed_{seed}"
    record_dir.mkdir(parents=True, exist_ok=True)
    (record_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    rows = []
    for task, pred in zip(test_tasks, predictions):
        rows.append(
            {
                "decision_id": str(task.decision_id),
                "series_id": str(task.series_id),
                "league_id": str(task.league_id),
                "phase": str(task.phase),
                "side": str(task.side),
                "as_of_date": _task_day(task),
                "expert_index": int(task.expert_index),
                "expert_hero_id": _task_hero_id(task),
                "candidate_ids": [int(h) for h in pred.candidate_ids],
                "scores": [float(score) for score in pred.scores],
                "ranking": [int(rank) for rank in pred.ranking],
                "latency_ms": float(pred.latency_ms),
                "candidate_policy": str(pred.candidate_policy),
                "score_kind": str(pred.score_kind),
            }
        )
    pd.DataFrame(rows).to_parquet(record_dir / "predictions.parquet", index=False)
    actual_updates = math.ceil(len(plan.tasks) / batch_size) * epochs
    metadata = {
        "arm": plan.name,
        "seed": int(seed),
        "algorithm": "A05_transformer",
        "git_provenance": dict(git_provenance),
        "hyperparams": dict(cfg["hyperparams"]),
        "n_train": int(len(plan.tasks)),
        "n_val": int(len(val_tasks)),
        "n_test": int(len(test_tasks)),
        "actual_updates_including_tail": int(actual_updates),
        "full_updates_floor_ignoring_tail": int((len(plan.tasks) // batch_size) * epochs),
        "budget_audit": plan.audit,
        "a01_dependency": False,
        "a01_note": "No fresh-fit or archived A01 is read; contrasts are between factorial arms.",
        "model_persisted": False,
    }
    (record_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return metadata


def execute(
    out_dir: str | Path,
    *,
    seeds: Sequence[int] = SEEDS,
    budget: int = BUDGET,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    replacement_slots: int = REPLACEMENT_SLOTS,
    n_boot: int = N_BOOT,
    include_raw_full: bool = True,
    smoke: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute the pre-registered runs and then render the factorial report."""

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if resume and (out / "protocol.json").exists():
        previous = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
        if previous.get("status") == "pre_registered" and not smoke:
            # A resumed confirmatory run must not silently change its frozen design.
            for key, expected in (
                ("seeds", [int(seed) for seed in seeds]),
                ("batch_size", int(batch_size)),
                ("epochs", int(epochs)),
                ("n_boot", int(n_boot)),
            ):
                if previous.get(key) != expected:
                    raise ValueError(f"resume would change frozen {key}: {previous.get(key)} -> {expected}")
    git_snapshot = _git_provenance()
    baseline, full = build_bundles()
    hero_ids = tuple(int(h) for h in baseline.hero_ids)
    cold_ids, cold_records = load_cold_heroes(hero_ids, BASELINE_CUTOFF)
    control_ids, control_audit = select_control_heroes(
        cold_ids,
        baseline.train,
        [task for task in full.train if _task_day(task) >= BASELINE_CUTOFF],
        cutoff=BASELINE_CUTOFF,
    )
    plans, design_audit = build_arms(
        baseline.train,
        full.train,
        cold_ids,
        control_ids,
        budget=budget,
        replacement_slots=replacement_slots,
        batch_size=batch_size,
        epochs=epochs,
        include_raw_full=include_raw_full,
    )
    cohort = cohort_frame(baseline, full, cold_ids)
    cohort.to_parquet(out / "cohort.parquet", index=False)
    confirmatory_settings = (
        not smoke
        and int(budget) == BUDGET
        and int(epochs) == EPOCHS
        and int(batch_size) == BATCH_SIZE
        and int(replacement_slots) == REPLACEMENT_SLOTS
        and tuple(int(seed) for seed in seeds) == SEEDS
    )
    protocol = {
        "title": "P1 cold-start factorial",
        "git_provenance": git_snapshot,
        "status": "pre_registered" if confirmatory_settings else "non_confirmatory_override",
        "baseline_cutoff_exclusive": BASELINE_CUTOFF,
        "extension_cutoff_exclusive": EXTENSION_CUTOFF,
        "blind_test_window": list(TEST_WINDOW),
        "seeds": [int(seed) for seed in seeds],
        "batch_size": int(batch_size),
        "epochs": int(epochs),
        "n_boot": int(n_boot),
        "minimum_cold_decisions": MIN_COLD_DECISIONS,
        "minimum_cold_series": MIN_COLD_SERIES,
        "cold_definition": (
            "In current action space; independent day-precision launch_date strictly > "
            "2026-09-01; confidence >= 0.5. No proxy first-use/first_year inference."
        ),
        "cold_hero_evidence": cold_records,
        "control_selection_audit": control_audit,
        "contrasts": list(CONTRASTS),
        "metrics": list(METRICS),
        "metric_direction": {m: ("lower" if m in LOWER_IS_BETTER else "higher") for m in METRICS},
        "multiplicity": (
            "Holm within each cohort x aggregation family of 3 contrasts x 4 metrics; "
            "the primary adjusted p comes from the cold-subset micro family."
        ),
        "cohort": {
            "n": int(len(cohort)),
            "n_cold": int(cohort["is_cold"].sum()),
            "n_cold_series": int(cohort.loc[cohort["is_cold"] == 1, "series_id"].nunique()),
            "n_series": int(cohort["series_id"].nunique()),
            "sha256": str(cohort.attrs["cohort_sha256"]),
        },
        "data_provenance": {
            "baseline": dict(baseline.corpus_provenance),
            "full_extension": dict(full.corpus_provenance),
            "launch_dates": launch_dates_provenance(),
        },
        "design": design_audit,
        "arm_specs": list(ARM_SPECS),
    }
    (out / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    run_metadata = []
    for spec in ARM_SPECS:
        name = str(spec["name"])
        if name not in plans:
            continue
        for seed in seeds:
            record_dir = out / "arms" / name / f"seed_{int(seed)}"
            if resume and (record_dir / "predictions.parquet").exists() and (record_dir / "metadata.json").exists():
                try:
                    previous_meta = json.loads((record_dir / "metadata.json").read_text(encoding="utf-8"))
                    previous_pred = pd.read_parquet(record_dir / "predictions.parquet")
                    expected_ids = [str(task.decision_id) for task in baseline.test]
                    valid = (
                        previous_meta.get("arm") == name
                        and int(previous_meta.get("seed", -1)) == int(seed)
                        and int(previous_meta.get("n_train", -1)) == len(plans[name].tasks)
                        and int(previous_meta.get("n_test", -1)) == len(baseline.test)
                        and previous_pred["decision_id"].astype(str).tolist() == expected_ids
                        and set(previous_pred["candidate_policy"].astype(str)) == {"full_legal_pool"}
                    )
                except (OSError, ValueError, KeyError, json.JSONDecodeError):
                    valid = False
                if valid:
                    previous_meta["resumed_existing"] = True
                    previous_meta["git_provenance"] = dict(git_snapshot)
                    previous_meta["resume_note"] = "Existing fit reused; provenance refreshed at resume time."
                    (record_dir / "metadata.json").write_text(
                        json.dumps(previous_meta, ensure_ascii=False, indent=2, default=str) + "\n",
                        encoding="utf-8",
                    )
                    run_metadata.append(previous_meta)
                    print(f"[cold-start-factorial] reuse {name} seed={seed}", flush=True)
                    continue
            print(f"[cold-start-factorial] fit {name} seed={seed}", flush=True)
            run_metadata.append(
                fit_and_archive(
                    plans[name],
                    int(seed),
                    out_dir=out,
                    val_tasks=full.val,
                    test_tasks=baseline.test,
                    batch_size=batch_size,
                    epochs=epochs,
                    git_provenance=git_snapshot,
                )
            )
    (out / "runs.json").write_text(
        json.dumps(run_metadata, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    from research.reports.cold_start_factorial import analyze

    result = analyze(out, n_boot=n_boot, write=True)
    return {"protocol": protocol, "report": result}


def dry_run(
    *,
    budget: int = BUDGET,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    replacement_slots: int = REPLACEMENT_SLOTS,
    include_raw_full: bool = True,
    smoke: bool = False,
) -> dict[str, Any]:
    """Build/audit the design without fitting or writing any artifact."""

    git_snapshot = _git_provenance()
    baseline, full = build_bundles()
    cold_ids, cold_records = load_cold_heroes(baseline.hero_ids, BASELINE_CUTOFF)
    extension = [task for task in full.train if _task_day(task) >= BASELINE_CUTOFF]
    control_ids, control_audit = select_control_heroes(
        cold_ids, baseline.train, extension, cutoff=BASELINE_CUTOFF
    )
    plans, design_audit = build_arms(
        baseline.train,
        full.train,
        cold_ids,
        control_ids,
        budget=budget,
        replacement_slots=replacement_slots,
        batch_size=batch_size,
        epochs=epochs,
        include_raw_full=include_raw_full,
    )
    cohort = cohort_frame(baseline, full, cold_ids)
    return {
        "dry_run": True,
        "would_write": False,
        "smoke": bool(smoke),
        "git_provenance": git_snapshot,
        "status": (
            "pre_registered"
            if not smoke
            and budget == BUDGET
            and epochs == EPOCHS
            and batch_size == BATCH_SIZE
            and replacement_slots == REPLACEMENT_SLOTS
            else "non_confirmatory_override"
        ),
        "budget": int(budget),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "seeds": [42] if smoke else list(SEEDS),
        "cold_hero_ids": list(cold_ids),
        "cold_hero_evidence": cold_records,
        "launch_dates_provenance": launch_dates_provenance(),
        "control_hero_ids": list(control_ids),
        "control_selection_audit": control_audit,
        "cohort": {
            "n": int(len(cohort)),
            "n_cold": int(cohort["is_cold"].sum()),
            "n_cold_series": int(cohort.loc[cohort["is_cold"] == 1, "series_id"].nunique()),
            "n_series": int(cohort["series_id"].nunique()),
            "sha256": str(cohort.attrs["cohort_sha256"]),
        },
        "design": design_audit,
        "output_dir": str(DEFAULT_OUT_DIR),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="actually fit and write results")
    parser.add_argument("--resume", action="store_true", help="reuse valid completed arm/seed archives")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--max-train-tasks", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--replacement-tasks", type=int, default=None)
    parser.add_argument("--n-boot", type=int, default=None)
    parser.add_argument(
        "--skip-raw-full", action="store_true", help="omit the descriptive raw-full arm"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="reduced real-data smoke: N=512, epochs=1, seed 42, 64 replacement slots",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    seeds = tuple(args.seeds) if args.seeds else ((42,) if args.smoke else SEEDS)
    budget = args.max_train_tasks if args.max_train_tasks is not None else (512 if args.smoke else BUDGET)
    epochs = args.epochs if args.epochs is not None else (1 if args.smoke else EPOCHS)
    batch_size = args.batch_size if args.batch_size is not None else BATCH_SIZE
    replacement = (
        args.replacement_tasks
        if args.replacement_tasks is not None
        else (64 if args.smoke else REPLACEMENT_SLOTS)
    )
    n_boot = args.n_boot if args.n_boot is not None else (100 if args.smoke else N_BOOT)
    include_raw_full = not args.skip_raw_full and not args.smoke
    if not args.run:
        plan = dry_run(
            budget=budget,
            epochs=epochs,
            batch_size=batch_size,
            replacement_slots=replacement,
            include_raw_full=include_raw_full,
            smoke=args.smoke,
        )
        print(json.dumps(plan, ensure_ascii=False, indent=2, default=str))
        print("\nDry-run only: nothing was written. Re-run with --run to execute.")
        return 0
    result = execute(
        args.out_dir,
        seeds=seeds,
        budget=budget,
        epochs=epochs,
        batch_size=batch_size,
        replacement_slots=replacement,
        n_boot=n_boot,
        include_raw_full=include_raw_full,
        smoke=args.smoke,
        resume=args.resume,
    )
    print(json.dumps({"output_dir": str(args.out_dir), "status": "complete"}, ensure_ascii=False))
    print(result["report"].get("primary", {}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
