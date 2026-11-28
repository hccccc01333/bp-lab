"""CLI for golden-hash freeze and submission-manifest validation.

Nothing is published; no leaderboard is live.  The validator returns the
protocol §7.1 status only (``eligible_for_scoring`` is a design-level label).

Usage::

    python -I scripts/validate_hokdraftbench_submission.py --freeze
    python -I scripts/validate_hokdraftbench_submission.py --validate path/to/manifest.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.bench.submission import freeze_golden, validate_submission  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true", help="recompute golden SHA256 snapshot")
    ap.add_argument("--validate", type=Path, default=None, help="JSON manifest to validate")
    args = ap.parse_args()
    if not args.freeze and args.validate is None:
        ap.error("give --freeze or --validate PATH")
    if args.freeze:
        payload = freeze_golden()
        print(f"[golden] {len(payload['inputs'])} inputs hashed; status={payload['status']}")
    if args.validate is not None:
        manifest = json.loads(args.validate.read_text(encoding="utf-8"))
        # Accept both a bare manifest and a full run report containing one.
        if "manifest" in manifest:
            manifest = manifest["manifest"]
        result = validate_submission(manifest)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
