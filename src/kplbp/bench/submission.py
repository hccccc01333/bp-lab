"""Golden-data hash freeze and submission-manifest validation (protocol §7.1).

Nothing here publishes data or opens submissions.  ``freeze_golden`` records
SHA256 of the local derived inputs so a run can be tied to a frozen snapshot;
``validate_submission`` implements the manifest completeness gate that yields
``pending_reproduction`` rather than a score when fields are missing.

Usage::

    python -I scripts/validate_hokdraftbench_submission.py --freeze
    python -I scripts/validate_hokdraftbench_submission.py --validate path/to/manifest.json
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from kplbp.paths import PROCESSED_DIR, REPORTS_DIR

ROOT = PROCESSED_DIR.parents[1]
GOLDEN_PATH = REPORTS_DIR / "hokdraftbench_v0" / "golden_hashes.json"

#: Protocol §7.1 — a submission missing any of these is pending_reproduction.
REQUIRED_FIELDS = (
    "protocol_version", "task_id", "track", "model_id", "code_commit",
    "config_hash", "seeds", "data_version", "table_data_version",
    "contract_version", "base_lag_days", "enactment_buffer_days",
    "feature_watermark", "as_of_date", "train_cutoff",
    "candidate_pool_definition", "training_validity", "candidate_coverage",
    "split_id", "hardware", "runtime_seconds", "asset_licenses",
)

GOLDEN_INPUTS: dict[str, Path] = {
    "games": PROCESSED_DIR / "games.parquet",
    "heroes": PROCESSED_DIR / "heroes.parquet",
    "meta_prior_91m": PROCESSED_DIR / "91m" / "meta_prior.npz",
    "peak_bp": ROOT / "dapan_bp" / "data" / "processed" / "player_bp_peak.parquet",
    "peak_bp_fresh": ROOT / "dapan_bp" / "data" / "processed" / "peak_bp_fresh.parquet",
}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze_golden(output: str | Path | None = None) -> dict[str, Any]:
    """Compute SHA256 for every golden input; paths stored repo-relative."""
    out = Path(output) if output else GOLDEN_PATH
    entries: dict[str, Any] = {}
    for name, path in GOLDEN_INPUTS.items():
        try:
            rel = str(path.relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            rel = str(path)  # defensive: never happens for in-repo paths
        entries[name] = {
            "path": rel,
            "exists": path.exists(),
            "sha256": sha256_file(path) if path.exists() else None,
            "bytes": path.stat().st_size if path.exists() else 0,
        }
    payload = {
        "protocol_version": "kplbp-bench/0.1.0",
        "status": "internal golden snapshot; data release TBD / 需确认",
        "inputs": entries,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def validate_submission(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Protocol §7.1 gate: missing metadata -> pending_reproduction, no score."""
    missing = [f for f in REQUIRED_FIELDS if f not in manifest or manifest[f] in (None, "", [])]
    # Cross-field checks that matter for leakage discipline.
    issues: list[str] = []
    # Version chain: a manifest may carry the harness-injected chain instead
    # of flat fields; map it before applying the §7.1 completeness gate.
    chain = manifest.get("version_chain", {})
    if isinstance(chain, Mapping):
        for src, dst in (
            ("contract_version", "contract_version"),
            ("code_commit", "code_commit"),
            ("config_hash", "config_hash"),
        ):
            if dst in missing and chain.get(src) not in (None, ""):
                missing.remove(dst)
        dv = chain.get("data_version")
        if "data_version" in missing and dv not in (None, "", "unknown"):
            missing.remove("data_version")
    lag = manifest.get("base_lag_days")
    if isinstance(lag, (int, float)) and lag < 2:
        issues.append("base_lag_days < 2 violates protocol §5.3 (91m snapshot leakage)")
    if manifest.get("training_validity") == "unknown":
        issues.append("training_validity=unknown -> pending_reproduction (§5.12)")
    if manifest.get("task_id") in ("T07", "T08", "T09"):
        issues.append("task is a non-scored open problem (§4.7–4.9)")
    status = "pending_reproduction" if (missing or issues) else "eligible_for_scoring"
    return {
        "status": status,
        "missing_fields": missing,
        "issues": issues,
        "required_fields": list(REQUIRED_FIELDS),
        "scored": False,  # no leaderboard is live; eligibility is design-only
    }
