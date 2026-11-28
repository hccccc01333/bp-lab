"""Run the Version Integrity Audit and write machine + human readable reports.

Usage
-----
    python scripts/run_version_integrity_audit.py
    python scripts/run_version_integrity_audit.py \
        --games data/processed/games.parquet \
        --versioning-dir data/processed/versioning \
        --out reports/version_integrity \
        --as-of-date 2026-10-27

The script is read-only with respect to every pre-existing file.  It only
creates/overwrites its two assigned outputs: ``audit.json`` and ``audit.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.versioning.audit import render_markdown, run_audit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=Path, default=ROOT / "data" / "processed" / "games.parquet")
    parser.add_argument("--heroes", type=Path, default=ROOT / "data" / "processed" / "heroes.parquet")
    parser.add_argument("--versioning-dir", type=Path, default=ROOT / "data" / "processed" / "versioning")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "version_integrity")
    parser.add_argument("--as-of-date", type=str, default=None)
    args = parser.parse_args()

    report = run_audit(args.games, args.heroes, args.versioning_dir, args.as_of_date)
    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / "audit.json"
    md_path = args.out / "audit.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print(json.dumps({
        "verdict": report["verdict"],
        "dataset_quality": report["dataset_quality"],
        "status_counts": report["status_counts"],
        "items": {str(i["item"]): i["status"] for i in report["items"]},
        "lineage_missing_data_version": report["items"][5]["metrics"]["artifacts_missing_data_version"],
        "json": str(json_path),
        "md": str(md_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
