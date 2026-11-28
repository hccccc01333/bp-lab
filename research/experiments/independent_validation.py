"""Offline, data-free P2 independent-validation protocol dry-run.

This module deliberately has no execution mode: it validates declarations and
local manifest hashes only.  It never fetches data, fits a model, writes a data
artifact, generates video, or produces scientific results.

Exit codes
----------
0   protocol valid and every declared input is ready
2   protocol/pre-registration validation error
3   protocol valid, but real inputs are missing/not ready (the default)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_DOC = ROOT / "docs" / "INDEPENDENT_VALIDATION_PROTOCOL.md"
ENTRYPOINT = Path(__file__).resolve()
PROTOCOL_ID = "P2-VALIDATION-v1.0"
A05_SEEDS = (42, 43, 44, 45, 46, 47, 48, 49)
BOOTSTRAP_SEED = 20261124
DEFAULT_BOOTSTRAP = 5000
SMALL_CLUSTER_BOOTSTRAP = 10000
HOLM_ALPHA = 0.05
A05_SESOI = 0.02
PAIRWISE_SESOI = 0.10
INFORMATION_CLASSES = (
    "intent",
    "exposure",
    "combo",
    "gap",
    "real_lane",
    "resource",
    "opponent_belief",
)
LEVEL_K_LABELS = ("L0", "L1", "L2", "L3", "L4")
ABLATIONS = ("knowledge", "value", "opponent", "search", "series")
FUTURE_WINDOWS = (
    ("W1", date(2026, 12, 1), date(2027, 1, 1)),
    ("W2", date(2027, 1, 1), date(2027, 2, 1)),
    ("W3", date(2027, 2, 1), date(2027, 3, 1)),
)
FORBIDDEN_DAPAN_FIELDS = (
    "masterScore",
    "target_won",
    "winCamp",
    "gameresult",
    "post_game_rating",
)
MAX_WINDOW_TEAM_OVERLAP = 0.20


@dataclass(frozen=True)
class ValidationResult:
    """Machine-readable dry-run result; JSON serialisation never touches data."""

    protocol_id: str
    protocol_ok: bool
    input_readiness: bool
    status: str
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    blocking_inputs: tuple[str, ...] = ()
    checks: Mapping[str, Any] = field(default_factory=dict)
    manifest_sha256: str | None = None

    @property
    def exit_code(self) -> int:
        if not self.protocol_ok:
            return 2
        return 0 if self.input_readiness else 3

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol_id": self.protocol_id,
            "protocol_ok": self.protocol_ok,
            "input_readiness": self.input_readiness,
            "status": self.status,
            "exit_code": self.exit_code,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "blocking_inputs": list(self.blocking_inputs),
            "checks": dict(self.checks),
            "manifest_sha256": self.manifest_sha256,
        }


def _mapping(value: Any, path: str, errors: list[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        errors.append(f"{path} must be a mapping")
        return {}
    return value


def _list(value: Any, path: str, errors: list[str]) -> list[Any]:
    if not isinstance(value, list):
        errors.append(f"{path} must be a list")
        return []
    return value


def _string_list(value: Any, path: str, errors: list[str]) -> list[str]:
    raw = _list(value, path, errors)
    result: list[str] = []
    for index, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            errors.append(f"{path}[{index}] must be a non-empty string")
        else:
            result.append(item.strip())
    return result


def _number(value: Any, path: str, errors: list[str]) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"{path} must be a finite number")
        return None
    result = float(value)
    if not math.isfinite(result):
        errors.append(f"{path} must be a finite number")
        return None
    return result


def _integer(value: Any, path: str, errors: list[str], *, minimum: int | None = None) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        errors.append(f"{path} must be an integer")
        return None
    if minimum is not None and value < minimum:
        errors.append(f"{path} must be >= {minimum}")
        return None
    return value


def _instant(value: Any, path: str, errors: list[str]) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{path} must be an ISO-8601 timestamp with a timezone")
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        errors.append(f"{path} must be an ISO-8601 timestamp")
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        errors.append(f"{path} must include a timezone")
        return None
    return parsed.astimezone(timezone.utc)


def _day(value: Any, path: str, errors: list[str]) -> date | None:
    if not isinstance(value, str):
        errors.append(f"{path} must be an ISO date (YYYY-MM-DD)")
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        errors.append(f"{path} must be an ISO date (YYYY-MM-DD)")
        return None


def _require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def _unique(values: Sequence[str], path: str, errors: list[str]) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    if duplicates:
        errors.append(f"{path} contains duplicates: {sorted(duplicates)}")


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def build_default_manifest() -> dict[str, Any]:
    """Return the frozen protocol skeleton with deliberately missing real inputs."""

    windows: list[dict[str, Any]] = []
    for window_id, start, end in FUTURE_WINDOWS:
        windows.append(
            {
                "id": window_id,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "training_cutoff": (datetime.combine(start, datetime.min.time()) - timedelta(seconds=1))
                .replace(tzinfo=timezone(timedelta(hours=8)))
                .isoformat(),
                "version": "<patch-id>",
                "ruleset": "kpl_global_bp",
                "team_disjoint_from": [],
                "train_teams": [],
                "evaluation_teams": [],
                "min_series": 30,
                "min_decisions": 200,
                "data_manifest": {
                    "path": None,
                    "sha256": None,
                    "game_order_source": "explicit_event_log",
                },
                "model_manifest": {
                    "code_commit": None,
                    "a05_sha256": None,
                    "a01_sha256": None,
                },
            }
        )

    return {
        "protocol_id": PROTOCOL_ID,
        "frozen_at": "2026-11-24T16:31:40+08:00",
        "a05": {
            "baseline": "A01",
            "seeds": list(A05_SEEDS),
            "candidate_policy": "full_legal_pool",
            "bootstrap": {
                "cluster": "series_id",
                "outer_cluster": None,
                "resamples": DEFAULT_BOOTSTRAP,
                "small_cluster_resamples": SMALL_CLUSTER_BOOTSTRAP,
                "seed": BOOTSTRAP_SEED,
            },
            "multiplicity": {"method": "holm", "alpha": HOLM_ALPHA},
            "sesoi_top3": A05_SESOI,
            "minimum_passing_windows": 3,
            "windows": windows,
        },
        "dapan": {
            "capture_id": None,
            "data_manifest": {
                "path": None,
                "sha256": None,
                "captured_at": "2026-11-24T16:31:40+08:00",
            },
            "independent_from": ["kpl_train", "kpl_val", "old_blind", "a05_windows"],
            "selection_audit_sha256": "pending-selection-audit-sha256",
            "real_team_labels": True,
            "cluster_columns": ["game_cluster_id", "account_cluster_id"],
            "pre_bp_rating": {
                "field": "pre_bp_rating",
                "captured_at_field": "rating_captured_at",
            },
            "forbidden_post_game_fields": list(FORBIDDEN_DAPAN_FIELDS),
            "estimands": {
                "style": {
                    "metric": "top3",
                    "sesoi": A05_SESOI,
                    "comparison": "with_team_style_vs_without",
                },
                "counter": {
                    "metric": "top3",
                    "sesoi": A05_SESOI,
                    "comparison": "counter_vs_no_counter",
                },
                "win": {
                    "metric": "brier",
                    "sesoi": 0.005,
                    "comparison": "rating_asof_vs_base_rate",
                },
            },
            "bootstrap": {
                "cluster": "game_cluster_id",
                "outer_cluster": "account_cluster_id",
                "resamples": DEFAULT_BOOTSTRAP,
                "small_cluster_resamples": SMALL_CLUSTER_BOOTSTRAP,
                "seed": BOOTSTRAP_SEED,
            },
        },
        "expert_stack": {
            "series_cluster_column": "series_id",
            "test_series_min": 30,
            "decisions_per_series_min": 4,
            "information_classes": list(INFORMATION_CLASSES),
            "level_k_labels": list(LEVEL_K_LABELS),
            "annotators_min": 3,
            "expert_annotators_min": 2,
            "repeat_fraction": 0.15,
            "agreement": {"alpha_min": 0.67, "method": "krippendorff"},
            "pairwise": {
                "sesoi": PAIRWISE_SESOI,
                "comparison": "full_stack_vs_L0",
                "blind": True,
            },
            "attestation_sha256": "pending-annotation-attestation-sha256",
            "ablations": list(ABLATIONS),
            "mechanism_gates": {
                "value": {"ece_max": 0.05, "brier_margin": 0.005},
                "opponent_nll": {"sesoi": 0.02, "direction": "lower_is_better"},
                "mcts": {
                    "alternating_zero_sum": True,
                    "illegal_rate_max": 0,
                    "probability_error_max": 1e-8,
                },
                "series_dp": {"calibrated_p_required_for_quality_claim": True},
            },
            "manifest": {
                "code_commit": "pending-code-commit",
                "answer_key_sha256": "pending-answer-key-sha256",
                "test_manifest_sha256": "pending-test-manifest-sha256",
            },
        },
    }


def _validate_protocol_header(
    data: Mapping[str, Any], errors: list[str], warnings: list[str]
) -> None:
    protocol_id = data.get("protocol_id")
    if protocol_id != PROTOCOL_ID:
        errors.append(f"protocol_id must be {PROTOCOL_ID!r}, got {protocol_id!r}")
    frozen_at = _instant(data.get("frozen_at"), "frozen_at", errors)
    if frozen_at is not None and frozen_at > datetime.now(timezone.utc):
        warnings.append("frozen_at is in the future; verify the pre-registration timestamp")


def _validate_bootstrap(
    value: Any,
    *,
    path: str,
    expected_cluster: str,
    expected_outer: str | None,
    errors: list[str],
) -> Mapping[str, Any]:
    bootstrap = _mapping(value, path, errors)
    _require(
        bootstrap.get("cluster") == expected_cluster,
        f"{path}.cluster must be {expected_cluster!r}",
        errors,
    )
    if expected_outer is None:
        _require(
            bootstrap.get("outer_cluster") is None,
            f"{path}.outer_cluster must be null for the primary A05 analysis",
            errors,
        )
    else:
        _require(
            bootstrap.get("outer_cluster") == expected_outer,
            f"{path}.outer_cluster must be {expected_outer!r}",
            errors,
        )
    for key, expected in (
        ("resamples", DEFAULT_BOOTSTRAP),
        ("small_cluster_resamples", SMALL_CLUSTER_BOOTSTRAP),
        ("seed", BOOTSTRAP_SEED),
    ):
        _require(
            bootstrap.get(key) == expected,
            f"{path}.{key} must be {expected}",
            errors,
        )
    return bootstrap


def _validate_a05(
    data: Mapping[str, Any], errors: list[str], warnings: list[str]
) -> tuple[dict[str, Any], list[str]]:
    blocking: list[str] = []
    a05 = _mapping(data.get("a05"), "a05", errors)
    _require(a05.get("baseline") == "A01", "a05.baseline must be A01", errors)
    _require(
        a05.get("candidate_policy") == "full_legal_pool",
        "a05.candidate_policy must be full_legal_pool",
        errors,
    )
    seeds = _list(a05.get("seeds"), "a05.seeds", errors)
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        errors.append("a05.seeds must contain only integers")
    else:
        _require(tuple(seeds) == A05_SEEDS, f"a05.seeds must be exactly {list(A05_SEEDS)}", errors)
    multiplicity = _mapping(a05.get("multiplicity"), "a05.multiplicity", errors)
    _require(
        multiplicity.get("method") == "holm", "a05.multiplicity.method must be holm", errors
    )
    _require(
        multiplicity.get("alpha") == HOLM_ALPHA,
        f"a05.multiplicity.alpha must be {HOLM_ALPHA}",
        errors,
    )
    sesoi = _number(a05.get("sesoi_top3"), "a05.sesoi_top3", errors)
    _require(sesoi == A05_SESOI, f"a05.sesoi_top3 must be {A05_SESOI}", errors)
    _require(
        a05.get("minimum_passing_windows") == 3,
        "a05.minimum_passing_windows must be 3",
        errors,
    )
    _validate_bootstrap(
        a05.get("bootstrap"),
        path="a05.bootstrap",
        expected_cluster="series_id",
        expected_outer=None,
        errors=errors,
    )

    windows = _list(a05.get("windows"), "a05.windows", errors)
    if len(windows) < 3:
        errors.append("a05.windows must contain at least three true future windows")
    window_checks: list[dict[str, Any]] = []
    evaluation_sets: dict[str, set[str]] = {}
    previous_end: date | None = None
    train_teams_by_window: dict[str, set[str]] = {}

    for index, raw_window in enumerate(windows):
        path = f"a05.windows[{index}]"
        window = _mapping(raw_window, path, errors)
        window_id = window.get("id")
        if not isinstance(window_id, str) or not window_id.strip():
            errors.append(f"{path}.id must be a non-empty string")
            window_id = f"<invalid-{index}>"
        start = _day(window.get("start"), f"{path}.start", errors)
        end = _day(window.get("end"), f"{path}.end", errors)
        cutoff = _instant(window.get("training_cutoff"), f"{path}.training_cutoff", errors)
        version = window.get("version")
        if not isinstance(version, str) or not version.strip():
            errors.append(f"{path}.version must be frozen before the window starts")
        ruleset = window.get("ruleset")
        _require(
            ruleset == "kpl_global_bp",
            f"{path}.ruleset must be kpl_global_bp in this protocol",
            errors,
        )
        disjoint_from = _string_list(
            window.get("team_disjoint_from"), f"{path}.team_disjoint_from", errors
        )
        train_teams = _string_list(window.get("train_teams"), f"{path}.train_teams", errors)
        evaluation_teams = _string_list(
            window.get("evaluation_teams"), f"{path}.evaluation_teams", errors
        )
        _unique(train_teams, f"{path}.train_teams", errors)
        _unique(evaluation_teams, f"{path}.evaluation_teams", errors)
        overlap = set(train_teams) & set(evaluation_teams)
        _require(not overlap, f"{path}: train/evaluation team leakage: {sorted(overlap)}", errors)
        for previous_window in disjoint_from:
            if previous_window not in train_teams:
                warnings.append(
                    f"{path}.team_disjoint_from includes {previous_window!r} not listed in train_teams"
                )
        if start is not None and end is not None:
            _require(start < end, f"{path}: start must be before end", errors)
            if cutoff is not None:
                local_start = datetime.combine(start, datetime.min.time()).replace(
                    tzinfo=timezone(timedelta(hours=8))
                )
                _require(
                    cutoff < local_start.astimezone(timezone.utc),
                    f"{path}: training_cutoff must precede the window start",
                    errors,
                )
            if previous_end is not None:
                _require(
                    start >= previous_end,
                    f"{path}: future windows must not overlap or go backwards",
                    errors,
                )
            previous_end = end
        min_series = _integer(
            window.get("min_series"), f"{path}.min_series", errors, minimum=1
        )
        min_decisions = _integer(
            window.get("min_decisions"), f"{path}.min_decisions", errors, minimum=1
        )
        _require(
            min_series is not None and min_series >= 30,
            f"{path}.min_series must be >= 30",
            errors,
        )
        _require(
            min_decisions is not None and min_decisions >= 200,
            f"{path}.min_decisions must be >= 200",
            errors,
        )

        data_manifest = _mapping(window.get("data_manifest"), f"{path}.data_manifest", errors)
        model_manifest = _mapping(
            window.get("model_manifest"), f"{path}.model_manifest", errors
        )
        missing: list[str] = []
        for key in ("path", "sha256"):
            value = data_manifest.get(key)
            if not isinstance(value, str) or not value.strip() or value.startswith("<"):
                missing.append(f"data_manifest.{key}")
        if data_manifest.get("game_order_source") != "explicit_event_log":
            errors.append(f"{path}.data_manifest.game_order_source must be explicit_event_log")
            missing.append("data_manifest.game_order_source")
        for key in ("code_commit", "a05_sha256", "a01_sha256"):
            value = model_manifest.get(key)
            if not isinstance(value, str) or not value.strip() or value.startswith("<"):
                missing.append(f"model_manifest.{key}")
        for key, values in (("train_teams", train_teams), ("evaluation_teams", evaluation_teams)):
            if not values or any(value.startswith("<") for value in values):
                missing.append(key)
        if missing:
            blocking.append(f"{path}: missing real inputs {', '.join(missing)}")

        evaluation_sets[window_id] = set(evaluation_teams)
        train_teams_by_window[window_id] = set(train_teams)
        window_checks.append(
            {
                "id": window_id,
                "start": start.isoformat() if start is not None else None,
                "end": end.isoformat() if end is not None else None,
                "training_cutoff": cutoff.isoformat() if cutoff is not None else None,
                "version": version,
                "chronological": start is not None and end is not None and start < end,
                "evaluation_team_count": len(evaluation_teams),
                "data_manifest_declared": not any(
                    item.startswith("data_manifest.") for item in missing
                ),
                "model_manifest_declared": not any(
                    item.startswith("model_manifest.") for item in missing
                ),
            }
        )

    if index >= 2 and len(windows) >= 3:
        ids = [str(window.get("id", "")) for window in windows[:3] if isinstance(window, Mapping)]
        for left in range(len(ids)):
            for right in range(left + 1, len(ids)):
                a, b = evaluation_sets.get(ids[left], set()), evaluation_sets.get(ids[right], set())
                if not a or not b:
                    continue
                overlap_rate = len(a & b) / min(len(a), len(b))
                _require(
                    overlap_rate <= MAX_WINDOW_TEAM_OVERLAP,
                    f"a05 windows {ids[left]}/{ids[right]} evaluation team overlap "
                    f"{overlap_rate:.1%} exceeds {MAX_WINDOW_TEAM_OVERLAP:.0%}",
                    errors,
                )
                if overlap_rate:
                    warnings.append(
                        f"a05 windows {ids[left]}/{ids[right]} share evaluation teams "
                        f"({overlap_rate:.1%}); report overlap sensitivity"
                    )
        for left in range(1, len(ids)):
            current = ids[left]
            earlier_train = set().union(
                *(train_teams_by_window.get(item, set()) for item in ids[:left])
            )
            leakage = evaluation_sets.get(current, set()) & earlier_train
            _require(
                not leakage,
                f"a05 window {current}: teams seen in earlier training: {sorted(leakage)}",
                errors,
            )

    for index, (window_id, start, end) in enumerate(FUTURE_WINDOWS):
        if index >= len(windows):
            break
        raw_window = windows[index]
        if not isinstance(raw_window, Mapping):
            continue
        _require(
            raw_window.get("id") == window_id,
            f"a05.windows[{index}].id must be {window_id!r}",
            errors,
        )
        _require(
            raw_window.get("start") == start.isoformat(),
            f"a05.windows[{index}].start must be {start.isoformat()}",
            errors,
        )
        _require(
            raw_window.get("end") == end.isoformat(),
            f"a05.windows[{index}].end must be {end.isoformat()}",
            errors,
        )

    if not blocking:
        blocking.append("a05: provide explicit series/game counts and verify cluster disjointness")
    checks = {
        "baseline": a05.get("baseline"),
        "candidate_policy": a05.get("candidate_policy"),
        "seeds": list(seeds),
        "multiplicity": dict(multiplicity),
        "bootstrap": dict(_mapping(a05.get("bootstrap"), "a05.bootstrap", [])),
        "windows": window_checks,
        "hierarchical_cluster_bootstrap": True,
    }
    return checks, blocking


def _validate_dapan(
    data: Mapping[str, Any], errors: list[str], warnings: list[str]
) -> tuple[dict[str, Any], list[str]]:
    blocking: list[str] = []
    dapan = _mapping(data.get("dapan"), "dapan", errors)
    capture_id = dapan.get("capture_id")
    if not isinstance(capture_id, str) or not capture_id.strip():
        blocking.append("dapan.capture_id: provide a genuinely new capture identifier")
    independent_from = _string_list(
        dapan.get("independent_from"), "dapan.independent_from", errors
    )
    required_independence = {"kpl_train", "kpl_val", "old_blind", "a05_windows"}
    _require(
        required_independence.issubset(set(independent_from)),
        "dapan.independent_from must exclude kpl_train, kpl_val, old_blind and a05_windows",
        errors,
    )
    _require(
        dapan.get("real_team_labels") is True,
        "dapan.real_team_labels must be true (target_won/account view is not a team label)",
        errors,
    )
    selection_audit = dapan.get("selection_audit_sha256")
    if (
        not isinstance(selection_audit, str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", selection_audit)
        or selection_audit.startswith("pending-")
    ):
        blocking.append(
            "dapan.selection_audit_sha256: missing capture selection/coverage audit attestation"
        )
    clusters = _string_list(dapan.get("cluster_columns"), "dapan.cluster_columns", errors)
    _require(
        tuple(clusters) == ("game_cluster_id", "account_cluster_id"),
        "dapan.cluster_columns must be [game_cluster_id, account_cluster_id]",
        errors,
    )
    _unique(clusters, "dapan.cluster_columns", errors)

    rating = _mapping(dapan.get("pre_bp_rating"), "dapan.pre_bp_rating", errors)
    for key in ("field", "captured_at_field"):
        if not isinstance(rating.get(key), str) or not rating.get(key, "").strip():
            errors.append(f"dapan.pre_bp_rating.{key} must name the pre-BP rating and timestamp")
        if not isinstance(rating.get(key), str) or not rating.get(key, "").strip() or rating.get(key, "").startswith("<"):
            blocking.append(f"dapan.pre_bp_rating.{key}: missing real pre-BP rating contract")
    forbidden = _string_list(
        dapan.get("forbidden_post_game_fields"),
        "dapan.forbidden_post_game_fields",
        errors,
    )
    _require(
        set(forbidden) == set(FORBIDDEN_DAPAN_FIELDS),
        f"dapan.forbidden_post_game_fields must include {list(FORBIDDEN_DAPAN_FIELDS)}",
        errors,
    )
    rating_field = rating.get("field")
    if isinstance(rating_field, str) and rating_field in forbidden:
        errors.append("dapan.pre_bp_rating.field cannot be a post-game field")

    data_manifest = _mapping(dapan.get("data_manifest"), "dapan.data_manifest", errors)
    for key in ("path", "sha256"):
        value = data_manifest.get(key)
        if not isinstance(value, str) or not value.strip() or value.startswith("<"):
            blocking.append(f"dapan.data_manifest.{key}: missing independent capture manifest")
    captured_at_raw = data_manifest.get("captured_at")
    captured_at = _instant(captured_at_raw, "dapan.data_manifest.captured_at", errors)
    if isinstance(captured_at_raw, str) and captured_at_raw.startswith("<"):
        blocking.append("dapan.data_manifest.captured_at: missing real capture timestamp")
    if captured_at is None and "captured_at" in data_manifest:
        data_manifest.pop("captured_at", None)

    _validate_bootstrap(
        dapan.get("bootstrap"),
        path="dapan.bootstrap",
        expected_cluster="game_cluster_id",
        expected_outer="account_cluster_id",
        errors=errors,
    )
    estimands = _mapping(dapan.get("estimands"), "dapan.estimands", errors)
    if set(estimands) != {"style", "counter", "win"}:
        errors.append("dapan.estimands must contain exactly style, counter and win")
    expected_estimands = {
        "style": ("top3", A05_SESOI, "with_team_style_vs_without"),
        "counter": ("top3", A05_SESOI, "counter_vs_no_counter"),
        "win": ("brier", 0.005, "rating_asof_vs_base_rate"),
    }
    estimand_checks: dict[str, Any] = {}
    for name, (metric, margin, comparison) in expected_estimands.items():
        raw = _mapping(estimands.get(name), f"dapan.estimands.{name}", errors)
        if raw.get("metric") != metric:
            errors.append(f"dapan.estimands.{name}.metric must be {metric!r}")
        if raw.get("sesoi") != margin:
            errors.append(f"dapan.estimands.{name}.sesoi must be {margin}")
        if raw.get("comparison") != comparison:
            errors.append(f"dapan.estimands.{name}.comparison must be {comparison!r}")
        estimand_checks[name] = dict(raw)

    if dapan.get("real_team_labels") is not True:
        warnings.append("Dapan dry-run cannot establish true team labels or capture independence")
    checks = {
        "capture_id": capture_id,
        "independent_from": independent_from,
        "real_team_labels": dapan.get("real_team_labels"),
        "selection_audit_sha256_declared": bool(
            isinstance(selection_audit, str)
            and re.fullmatch(r"[0-9a-fA-F]{64}", selection_audit)
            and not selection_audit.startswith("pending-")
        ),
        "clusters": clusters,
        "pre_bp_rating": dict(rating),
        "forbidden_post_game_fields": forbidden,
        "estimands": estimand_checks,
        "bootstrap": dict(_mapping(dapan.get("bootstrap"), "dapan.bootstrap", [])),
        "hierarchical_cluster_bootstrap": True,
    }
    return checks, blocking


def _validate_expert_stack(
    data: Mapping[str, Any], errors: list[str], warnings: list[str]
) -> tuple[dict[str, Any], list[str]]:
    blocking: list[str] = []
    expert = _mapping(data.get("expert_stack"), "expert_stack", errors)
    _require(
        expert.get("series_cluster_column") == "series_id",
        "expert_stack.series_cluster_column must be series_id",
        errors,
    )
    min_series = _integer(
        expert.get("test_series_min"), "expert_stack.test_series_min", errors, minimum=1
    )
    min_decisions = _integer(
        expert.get("decisions_per_series_min"),
        "expert_stack.decisions_per_series_min",
        errors,
        minimum=1,
    )
    _require(
        min_series is not None and min_series >= 30,
        "expert_stack.test_series_min must be >= 30",
        errors,
    )
    _require(
        min_decisions is not None and min_decisions >= 4,
        "expert_stack.decisions_per_series_min must be >= 4",
        errors,
    )
    information = _string_list(
        expert.get("information_classes"), "expert_stack.information_classes", errors
    )
    levels = _string_list(expert.get("level_k_labels"), "expert_stack.level_k_labels", errors)
    _require(
        tuple(information) == INFORMATION_CLASSES,
        f"expert_stack.information_classes must be exactly {list(INFORMATION_CLASSES)}",
        errors,
    )
    _require(
        tuple(levels) == LEVEL_K_LABELS,
        f"expert_stack.level_k_labels must be exactly {list(LEVEL_K_LABELS)}",
        errors,
    )
    annotators = _integer(
        expert.get("annotators_min"), "expert_stack.annotators_min", errors, minimum=1
    )
    experts = _integer(
        expert.get("expert_annotators_min"),
        "expert_stack.expert_annotators_min",
        errors,
        minimum=1,
    )
    _require(annotators is not None and annotators >= 3, "annotators_min must be >= 3", errors)
    _require(experts is not None and experts >= 2, "expert_annotators_min must be >= 2", errors)
    _require(
        experts is None or annotators is None or experts <= annotators,
        "expert_annotators_min cannot exceed annotators_min",
        errors,
    )
    repeat = _number(expert.get("repeat_fraction"), "expert_stack.repeat_fraction", errors)
    _require(
        repeat is not None and 0.10 <= repeat <= 0.20,
        "expert_stack.repeat_fraction must be between 0.10 and 0.20",
        errors,
    )
    agreement = _mapping(expert.get("agreement"), "expert_stack.agreement", errors)
    _require(
        agreement.get("method") == "krippendorff",
        "expert_stack.agreement.method must be krippendorff",
        errors,
    )
    _require(
        agreement.get("alpha_min") == 0.67,
        "expert_stack.agreement.alpha_min must be 0.67",
        errors,
    )

    pairwise = _mapping(expert.get("pairwise"), "expert_stack.pairwise", errors)
    _require(pairwise.get("sesoi") == PAIRWISE_SESOI, "pairwise.sesoi must be 0.10", errors)
    _require(
        pairwise.get("comparison") == "full_stack_vs_L0",
        "pairwise.comparison must be full_stack_vs_L0",
        errors,
    )
    _require(pairwise.get("blind") is True, "pairwise.blind must be true", errors)
    ablations = _string_list(expert.get("ablations"), "expert_stack.ablations", errors)
    _require(
        tuple(ablations) == ABLATIONS,
        f"expert_stack.ablations must be exactly {list(ABLATIONS)}",
        errors,
    )
    _unique(ablations, "expert_stack.ablations", errors)

    gates = _mapping(expert.get("mechanism_gates"), "expert_stack.mechanism_gates", errors)
    value = _mapping(gates.get("value"), "expert_stack.mechanism_gates.value", errors)
    _require(value.get("ece_max") == 0.05, "value.ece_max must be 0.05", errors)
    _require(value.get("brier_margin") == 0.005, "value.brier_margin must be 0.005", errors)
    nll = _mapping(
        gates.get("opponent_nll"), "expert_stack.mechanism_gates.opponent_nll", errors
    )
    _require(nll.get("sesoi") == 0.02, "opponent_nll.sesoi must be 0.02", errors)
    _require(
        nll.get("direction") == "lower_is_better",
        "opponent_nll.direction must be lower_is_better",
        errors,
    )
    mcts = _mapping(gates.get("mcts"), "expert_stack.mechanism_gates.mcts", errors)
    _require(
        mcts.get("alternating_zero_sum") is True,
        "mcts.alternating_zero_sum must be true",
        errors,
    )
    _require(mcts.get("illegal_rate_max") == 0, "mcts.illegal_rate_max must be 0", errors)
    _require(
        mcts.get("probability_error_max") == 1e-8,
        "mcts.probability_error_max must be 1e-8",
        errors,
    )
    series = _mapping(
        gates.get("series_dp"), "expert_stack.mechanism_gates.series_dp", errors
    )
    _require(
        series.get("calibrated_p_required_for_quality_claim") is True,
        "series_dp.calibrated_p_required_for_quality_claim must be true",
        errors,
    )

    manifest = _mapping(expert.get("manifest"), "expert_stack.manifest", errors)
    for key in ("code_commit", "answer_key_sha256", "test_manifest_sha256"):
        value = manifest.get(key)
        declared = isinstance(value, str) and bool(value.strip())
        if not declared:
            errors.append(f"expert_stack.manifest.{key} must be a non-empty frozen-input digest/id")
        if not declared or value.startswith(("<", "pending-")):
            blocking.append(f"expert_stack.manifest.{key}: missing frozen blind-test input")
    attestation = expert.get("attestation_sha256")
    if (
        not isinstance(attestation, str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", attestation)
        or attestation.startswith("pending-")
    ):
        blocking.append(
            "expert_stack.attestation_sha256: missing blinded annotation/agreement/pairwise attestation"
        )
    blocking.append(
        "expert_stack: provide >=3 annotators (>=2 experts), codebook agreement and real pairwise answers"
    )

    checks = {
        "series_disjoint": True,
        "information_classes": information,
        "level_k_labels": levels,
        "annotators_min": annotators,
        "expert_annotators_min": experts,
        "repeat_fraction": repeat,
        "agreement": dict(agreement),
        "pairwise": dict(pairwise),
        "attestation_sha256_declared": bool(
            isinstance(attestation, str)
            and re.fullmatch(r"[0-9a-fA-F]{64}", attestation)
            and not attestation.startswith("pending-")
        ),
        "ablations": ablations,
        "mechanism_gates": dict(gates),
    }
    return checks, blocking


def _validate_declared_manifest(
    manifest: Mapping[str, Any], errors: list[str]
) -> None:
    """Validate an optional extra manifest (e.g. a future-window data manifest).

    Only keys needed for isolation/provenance are checked.  The file's data
    content is never read by the dry-run, so this cannot certify capture truth.
    """

    protocol_id = manifest.get("protocol_id")
    _require(protocol_id == PROTOCOL_ID, "declared_manifest.protocol_id mismatch", errors)
    for key in ("window_id", "captured_at", "game_order_source"):
        value = manifest.get(key)
        if not isinstance(value, str) or not value.strip() or value.startswith("<"):
            errors.append(f"declared_manifest.{key} must be a non-empty string")
    if manifest.get("game_order_source") != "explicit_event_log":
        errors.append("declared_manifest.game_order_source must be explicit_event_log")
    _instant(manifest.get("captured_at"), "declared_manifest.captured_at", errors)
    for key in ("training_cutoff", "window_start", "window_end"):
        _instant(manifest.get(key), f"declared_manifest.{key}", errors)
    cutoff = _instant(manifest.get("training_cutoff"), "declared_manifest.training_cutoff", [])
    start = _instant(manifest.get("window_start"), "declared_manifest.window_start", [])
    end = _instant(manifest.get("window_end"), "declared_manifest.window_end", [])
    if cutoff is not None and start is not None:
        _require(cutoff < start, "declared_manifest training_cutoff must precede window_start", errors)
    if start is not None and end is not None:
        _require(start < end, "declared_manifest window_start must precede window_end", errors)
    for key in ("game_cluster_column", "account_cluster_column", "team_label_blue", "team_label_red"):
        value = manifest.get(key)
        if not isinstance(value, str) or not value.strip() or value.startswith("<"):
            errors.append(f"declared_manifest.{key} must name a real contract field")
    _require(
        manifest.get("game_cluster_column") == "game_cluster_id",
        "declared_manifest.game_cluster_column must be game_cluster_id",
        errors,
    )
    _require(
        manifest.get("account_cluster_column") == "account_cluster_id",
        "declared_manifest.account_cluster_column must be account_cluster_id",
        errors,
    )
    series_ids = _string_list(manifest.get("series_ids"), "declared_manifest.series_ids", errors)
    _unique(series_ids, "declared_manifest.series_ids", errors)
    _require(bool(series_ids), "declared_manifest.series_ids cannot be empty", errors)
    series_count = _integer(
        manifest.get("series_count"), "declared_manifest.series_count", errors, minimum=1
    )
    _require(
        series_count == len(series_ids),
        "declared_manifest.series_count must equal len(series_ids)",
        errors,
    )
    game_count = _integer(
        manifest.get("game_count"), "declared_manifest.game_count", errors, minimum=1
    )
    decision_count = manifest.get("decision_count")
    if (
        not isinstance(decision_count, int)
        or isinstance(decision_count, bool)
        or decision_count <= 0
    ):
        errors.append("declared_manifest.decision_count must be a positive integer")
    elif game_count is not None:
        _require(
            decision_count >= game_count,
            "declared_manifest.decision_count must be >= game_count",
            errors,
        )
    disjointness = _mapping(
        manifest.get("cluster_disjointness"), "declared_manifest.cluster_disjointness", errors
    )
    for key in ("series_ids_vs_other_windows", "game_cluster_ids_vs_other_windows"):
        _require(
            disjointness.get(key) == "declared_disjoint",
            f"declared_manifest.cluster_disjointness.{key} must be declared_disjoint",
            errors,
        )
    train_teams = _string_list(manifest.get("train_teams"), "declared_manifest.train_teams", errors)
    evaluation_teams = _string_list(
        manifest.get("evaluation_teams"), "declared_manifest.evaluation_teams", errors
    )
    overlap = set(train_teams) & set(evaluation_teams)
    _require(not overlap, f"declared_manifest train/evaluation team leakage: {sorted(overlap)}", errors)


def _check_local_inputs(
    data: Mapping[str, Any], *, root: Path, errors: list[str], blocking: list[str]
) -> list[dict[str, Any]]:
    references: list[tuple[str, Any]] = []
    a05 = data.get("a05")
    if isinstance(a05, Mapping):
        for index, window in enumerate(_list(a05.get("windows"), "a05.windows", [])):
            if isinstance(window, Mapping):
                manifest = window.get("data_manifest")
                if isinstance(manifest, Mapping):
                    references.append((f"a05.windows[{index}].data_manifest", manifest))
    dapan = data.get("dapan")
    if isinstance(dapan, Mapping):
        manifest = dapan.get("data_manifest")
        if isinstance(manifest, Mapping):
            references.append(("dapan.data_manifest", manifest))

    checks: list[dict[str, Any]] = []
    for path_label, manifest in references:
        raw_path = manifest.get("path")
        expected_hash = manifest.get("sha256")
        if not isinstance(raw_path, str) or not raw_path.strip() or raw_path.startswith("<"):
            blocking.append(f"{path_label}.path: local input file not declared")
            continue
        candidate = Path(raw_path).expanduser()
        resolved = candidate if candidate.is_absolute() else root / candidate
        item: dict[str, Any] = {"path": str(resolved), "declared": True}
        if not resolved.is_file():
            errors.append(f"{path_label}: local input file does not exist: {resolved}")
            blocking.append(f"{path_label}: local input file is missing")
            item["exists"] = False
            checks.append(item)
            continue
        item["exists"] = True
        if (
            not isinstance(expected_hash, str)
            or expected_hash.startswith("<")
            or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash)
        ):
            errors.append(f"{path_label}.sha256 must be a 64-character SHA-256 digest")
            blocking.append(f"{path_label}.sha256: missing/invalid digest")
            item["sha256_match"] = False
            checks.append(item)
            continue
        actual_hash = _file_sha256(resolved)
        matches = actual_hash.lower() == expected_hash.lower()
        item["sha256_match"] = matches
        item["actual_sha256"] = actual_hash
        if not matches:
            errors.append(f"{path_label}: SHA-256 mismatch for {resolved}")
            blocking.append(f"{path_label}: SHA-256 mismatch")
        if path_label.startswith(("a05.", "dapan.")):
            try:
                sidecar_text = resolved.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                errors.append(f"{path_label}: cannot read JSON sidecar for dry-run: {exc}")
                item["sidecar_valid"] = False
            else:
                try:
                    sidecar = json.loads(sidecar_text)
                except json.JSONDecodeError as exc:
                    errors.append(f"{path_label}: invalid JSON sidecar: {exc}")
                    item["sidecar_valid"] = False
                else:
                    item["sidecar_valid"] = True
                    local_errors: list[str] = []
                    sidecar_mapping = _mapping(sidecar, "declared_manifest", local_errors)
                    _validate_declared_manifest(sidecar_mapping, local_errors)
                    if path_label.startswith("a05.windows["):
                        window_index_text = path_label[len("a05.windows[") :].split("]", 1)[0]
                        try:
                            window_index = int(window_index_text)
                        except ValueError:
                            window_index = -1
                        raw_windows = a05.get("windows") if isinstance(a05, Mapping) else None
                        if (
                            0 <= window_index < len(raw_windows)
                            and isinstance(raw_windows[window_index], Mapping)
                            and isinstance(sidecar_mapping, Mapping)
                        ):
                            raw_window = raw_windows[window_index]
                            window_id = raw_window.get("id")
                            if sidecar_mapping.get("window_id") != window_id:
                                local_errors.append("sidecar window_id does not match the window")
                            cutoff = _instant(
                                sidecar_mapping.get("training_cutoff"),
                                "sidecar.training_cutoff",
                                [],
                            )
                            start = _instant(
                                sidecar_mapping.get("window_start"),
                                "sidecar.window_start",
                                [],
                            )
                            end = _instant(
                                sidecar_mapping.get("window_end"),
                                "sidecar.window_end",
                                [],
                            )
                            local_start = _day(raw_window.get("start"), "window.start", [])
                            local_end = _day(raw_window.get("end"), "window.end", [])
                            if start is not None and local_start is not None:
                                expected_start = datetime.combine(
                                    local_start, datetime.min.time()
                                ).replace(tzinfo=timezone(timedelta(hours=8)))
                                if start != expected_start.astimezone(timezone.utc):
                                    local_errors.append("sidecar window_start does not match the window")
                            if end is not None and local_end is not None:
                                expected_end = datetime.combine(
                                    local_end, datetime.min.time()
                                ).replace(tzinfo=timezone(timedelta(hours=8)))
                                if end != expected_end.astimezone(timezone.utc):
                                    local_errors.append("sidecar window_end does not match the window")
                            if cutoff is not None and start is not None and cutoff >= start:
                                local_errors.append("sidecar training_cutoff must precede window_start")
                            sidecar_series = sidecar_mapping.get("series_count")
                            sidecar_decisions = sidecar_mapping.get("decision_count")
                            minimum_series = raw_window.get("min_series")
                            minimum_decisions = raw_window.get("min_decisions")
                            if (
                                isinstance(sidecar_series, int)
                                and isinstance(minimum_series, int)
                                and sidecar_series < minimum_series
                            ):
                                local_errors.append("sidecar series_count is below the registered minimum")
                            if (
                                isinstance(sidecar_decisions, int)
                                and isinstance(minimum_decisions, int)
                                and sidecar_decisions < minimum_decisions
                            ):
                                local_errors.append("sidecar decision_count is below the registered minimum")
                            sidecar_train = set(
                                _string_list(
                                    sidecar_mapping.get("train_teams"),
                                    "sidecar.train_teams",
                                    local_errors,
                                )
                            )
                            sidecar_eval = set(
                                _string_list(
                                    sidecar_mapping.get("evaluation_teams"),
                                    "sidecar.evaluation_teams",
                                    local_errors,
                                )
                            )
                            if sidecar_train & sidecar_eval:
                                local_errors.append("sidecar train/evaluation teams overlap")
                            if sidecar_train != set(
                                _string_list(raw_window.get("train_teams"), "window.train_teams", [])
                            ):
                                local_errors.append("sidecar train_teams do not match the window manifest")
                            if sidecar_eval != set(
                                _string_list(
                                    raw_window.get("evaluation_teams"),
                                    "window.evaluation_teams",
                                    [],
                                )
                            ):
                                local_errors.append(
                                    "sidecar evaluation_teams do not match the window manifest"
                                )
                            item["window_id_match"] = sidecar_mapping.get("window_id") == window_id
                            item["series_count"] = sidecar_series
                            item["decision_count"] = sidecar_decisions
                            item["game_count"] = sidecar_mapping.get("game_count")
                            disjointness = sidecar_mapping.get("cluster_disjointness")
                            item["cluster_disjointness_declared"] = bool(
                                isinstance(disjointness, Mapping)
                                and disjointness.get("series_ids_vs_other_windows")
                                == "declared_disjoint"
                                and disjointness.get("game_cluster_ids_vs_other_windows")
                                == "declared_disjoint"
                            )
                    disjointness = sidecar_mapping.get("cluster_disjointness")
                    item["cluster_disjointness_declared"] = bool(
                        isinstance(disjointness, Mapping)
                        and disjointness.get("series_ids_vs_other_windows")
                        == "declared_disjoint"
                        and disjointness.get("game_cluster_ids_vs_other_windows")
                        == "declared_disjoint"
                    )
                    if local_errors:
                        errors.extend(f"{path_label}: {message}" for message in local_errors)
        checks.append(item)
    return checks


def validate_manifest(
    manifest: Any,
    *,
    root: str | Path = ROOT,
    require_inputs: bool = True,
) -> ValidationResult:
    """Validate a protocol manifest without reading any scientific data content."""

    errors: list[str] = []
    warnings: list[str] = []
    blocking: list[str] = []
    data = _mapping(manifest, "manifest", errors)
    canonical = json.dumps(_jsonable(data), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    manifest_hash = _sha256_text(canonical)

    if not PROTOCOL_DOC.is_file():
        errors.append(f"protocol document is missing: {PROTOCOL_DOC}")
    _validate_protocol_header(data, errors, warnings)
    a05_checks, a05_blocking = _validate_a05(data, errors, warnings)
    dapan_checks, dapan_blocking = _validate_dapan(data, errors, warnings)
    expert_checks, expert_blocking = _validate_expert_stack(data, errors, warnings)
    blocking.extend(a05_blocking)
    blocking.extend(dapan_blocking)
    blocking.extend(expert_blocking)

    if require_inputs:
        input_checks = _check_local_inputs(data, root=Path(root), errors=errors, blocking=blocking)
    else:
        input_checks = []
        warnings.append("local input files were not checked (--protocol-only)")

    protocol_ok = not errors
    if not protocol_ok:
        status = "INVALID"
    elif not blocking and require_inputs:
        status = "READY_FOR_SEPARATE_EXECUTION"
    else:
        status = "PROTOCOL_VALID_INPUTS_BLOCKED"
    input_readiness = protocol_ok and not blocking and require_inputs
    if not protocol_ok and blocking:
        warnings.append("real inputs are also missing; fix protocol errors before supplying them")

    return ValidationResult(
        protocol_id=str(data.get("protocol_id", "<missing>")),
        protocol_ok=protocol_ok,
        input_readiness=input_readiness,
        status=status,
        errors=tuple(errors),
        warnings=tuple(warnings),
        blocking_inputs=tuple(dict.fromkeys(blocking)),
        checks={
            "a05": a05_checks,
            "dapan": dapan_checks,
            "expert_stack": expert_checks,
            "local_inputs": input_checks,
            "rules": {
                "no_external_calls": True,
                "no_training": True,
                "no_data_generation": True,
                "no_video_generation": True,
                "no_commit_or_push": True,
                "full_legal_pool": True,
                "hierarchical_cluster_bootstrap": True,
                "holm": True,
                "sesoi_and_equivalence": True,
                "old_data_substitution_forbidden": True,
            },
        },
        manifest_sha256=manifest_hash,
    )


def dry_run(
    *,
    manifest_path: str | Path | None = None,
    require_inputs: bool = True,
    root: str | Path = ROOT,
) -> ValidationResult:
    """Validate either the frozen skeleton or an explicit local YAML manifest."""

    if manifest_path is None:
        return validate_manifest(build_default_manifest(), root=root, require_inputs=require_inputs)
    path = Path(manifest_path).expanduser()
    if not path.is_absolute():
        path = Path(root) / path
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read manifest {path}: {exc}") from exc
    try:
        manifest = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML manifest {path}: {exc}") from exc
    if manifest is None:
        raise ValueError(f"manifest is empty: {path}")
    result = validate_manifest(manifest, root=path.parent, require_inputs=require_inputs)
    # The caller-provided path is part of the provenance, not the canonical content.
    return ValidationResult(
        protocol_id=result.protocol_id,
        protocol_ok=result.protocol_ok,
        input_readiness=result.input_readiness,
        status=result.status,
        errors=result.errors,
        warnings=result.warnings,
        blocking_inputs=result.blocking_inputs,
        checks={**result.checks, "manifest_path": str(path.resolve())},
        manifest_sha256=result.manifest_sha256,
    )


def _render_text(result: ValidationResult) -> str:
    lines = [
        "P2 independent-validation dry-run",
        f"status: {result.status}",
        f"protocol_ok: {str(result.protocol_ok).lower()}",
        f"input_readiness: {str(result.input_readiness).lower()}",
        f"exit_code: {result.exit_code}",
        f"manifest_sha256: {result.manifest_sha256}",
        "no external calls / no training / no data generation / no video / no commit-push",
    ]
    if result.errors:
        lines.append("errors:")
        lines.extend(f"  - {item}" for item in result.errors)
    if result.warnings:
        lines.append("warnings:")
        lines.extend(f"  - {item}" for item in result.warnings)
    if result.blocking_inputs:
        lines.append("blocking inputs:")
        lines.extend(f"  - {item}" for item in result.blocking_inputs)
    if not result.blocking_inputs and result.protocol_ok:
        lines.append("blocking inputs: none declared; real-data audits are still required")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline P2 independent-validation protocol dry-run (no execution mode)."
    )
    parser.add_argument("--dry-run", action="store_true", help="validate protocol declarations only")
    parser.add_argument("--manifest", type=Path, help="optional protocol manifest YAML")
    parser.add_argument(
        "--protocol-only",
        action="store_true",
        help="validate frozen protocol fields without checking local input files",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail if protocol is valid but real inputs are blocked (does not fetch inputs)",
    )
    parser.add_argument("--json", action="store_true", help="print a machine-readable JSON result")
    parser.add_argument(
        "--output",
        type=Path,
        help="optional path for the JSON dry-run report; no data artifacts are generated",
    )
    args = parser.parse_args(argv)
    if not args.dry_run:
        parser.error("only --dry-run is supported; this entrypoint never executes experiments")
    try:
        result = dry_run(
            manifest_path=args.manifest,
            require_inputs=not args.protocol_only,
        )
    except (ValueError, RuntimeError) as exc:
        payload = {
            "protocol_id": PROTOCOL_ID,
            "protocol_ok": False,
            "input_readiness": False,
            "status": "INVALID",
            "exit_code": 2,
            "errors": [str(exc)],
            "warnings": [],
            "blocking_inputs": [],
            "checks": {},
            "manifest_sha256": None,
        }
        if args.output:
            args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(_render_text(ValidationResult(**payload)))
        return 2

    if args.output:
        args.output.write_text(
            json.dumps(result.as_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    if args.json:
        print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
    else:
        print(_render_text(result))
    if args.strict and result.protocol_ok and not result.input_readiness:
        return 3
    return result.exit_code


if __name__ == "__main__":  # pragma: no cover - exercised via subprocess/CLI tests
    sys.exit(main())
