"""Backfill deterministic provenance sidecars for historical artifacts.

The sidecars do NOT claim that old artifacts were built from the current
golden dataset.  They record ``data_version: untraceable`` and
``lineage_status: retro_untraceable`` so the audit can count and isolate them.
No result file is modified in place.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from kplbp.versioning.audit import _has_data_version

ROOT = Path(".")
VERSIONING = ROOT / "data/processed/versioning"


def targets():
    for p in (ROOT / "data/models").rglob("*"):
        if p.is_file() and "Qwen3-0.6B" not in p.parts:
            yield p
    for group, exts in (
        ("runs", {".pt", ".joblib", ".npz", ".safetensors", ".json", ".jsonl", ".csv"}),
        ("reports", {".json", ".jsonl", ".csv", ".npz", ".parquet"}),
    ):
        for p in (ROOT / group).rglob("*"):
            if p.is_file() and p.suffix.lower() in exts and "version_integrity" not in p.parts:
                yield p
    for p in (ROOT / "data/processed").glob("*.npz"):
        yield p


def main() -> int:
    manifest = json.loads((VERSIONING / "build_manifest.json").read_text(encoding="utf-8"))
    built_at = datetime.now().astimezone().isoformat()
    created = 0
    for path in targets():
        if _has_data_version(path):
            continue
        sidecar = path.with_name(path.name + ".data_version.json")
        payload = {
            "data_version": "untraceable",
            "dataset_version": "untraceable",
            "lineage_status": "retro_untraceable",
            "contract_version": manifest.get("contract_version", "1.0.0"),
            "current_canonical_data_version": manifest.get("data_version"),
            "built_at": built_at,
            "artifact": str(path.relative_to(ROOT)).replace("\\", "/"),
            "source_files": ["unknown"],
            "note": "历史产物无法追溯训练数据版本；仅作血缘登记，不得当作当前黄金数据集产出的结果。",
        }
        sidecar.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        created += 1
    print(f"[lineage] created {created} retro sidecars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
