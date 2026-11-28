"""Q1 diagnostic: cross-origin replication of the recent-window advantage.

Protocol: docs/prereg_window_rolling.md (written before any run).
Only the test window changes across arms; algorithms / window length / snapshot
lag / seeds / statistics are fixed. Uses the existing unified benchmark harness.

    python scripts/experiment_window_rolling.py --smoke   # pipeline check
    python scripts/experiment_window_rolling.py            # formal run

Outputs never overwrite existing reports.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.bench import runner  # noqa: E402
from kplbp.bench import tasks as bench_tasks  # noqa: E402

ORIGINS = [
    ("O1", "2026-04-01", "2026-05-01", "2026-04-30"),
    ("O2", "2026-06-01", "2026-07-01", "2026-06-30"),
    ("O3", "2026-08-01", "2026-09-01", "2026-08-31"),
    ("O4", "2026-10-01", "2026-11-01", "2026-10-31"),
]
ALGORITHMS = ["meta_prior", "meta_prior_lagged_91m", "recent_window_prior"]
BASELINE = "meta_prior_lagged_91m"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="small pipeline check; not a result")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-dir", type=Path, default=None)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    smoke = bool(args.smoke)
    out_dir = args.out_dir or Path(
        "reports/bench_window_rolling_p0_smoke" if smoke else "reports/bench_window_rolling_p0"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    windows = bench_tasks.DEFAULT_SPLIT_WINDOWS
    original_test = windows["test"]
    seed_list = [42] if smoke else args.seeds
    manifest = {
        "protocol": "docs/prereg_window_rolling.md (P0 correction 2026-11-24)",
        "status": "SMOKE_PIPELINE_CHECK" if smoke else "DIAGNOSTIC_ONLY",
        "p0_fix": (
            "recent_window_prior uses add-one smoothed counts from "
            "[as_of-60d, as_of) only; no full-corpus hero rates"
        ),
        "invalidates": (
            None if smoke else
            "reports/bench_window_rolling/manifest_20261122T064711_f88c7724.json"
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "contract_status": (
            "dataset_quality=degraded; audit item 1 blocked; "
            "see reports/version_integrity/certification_progress_20261121.md"
        ),
        "scope": "A-layer agreement with reconstructed coach actions only; no win-rate claim",
        "origins": [dict(zip(("id", "start", "end", "as_of"), o)) for o in ORIGINS],
        "algorithms": ALGORITHMS,
        "baseline": BASELINE,
        "seeds": seed_list,
        "n_boot": args.n_boot if not smoke else 100,
        "sample": 100 if smoke else 100000,
        "runs": {},
    }

    try:
        for oid, start, end, as_of in ORIGINS:
            windows["test"] = (start, end)
            origin_dir = out_dir / oid
            origin_dir.mkdir(parents=True, exist_ok=True)
            cli = [
                "--split", "test",
                "--as-of-date", as_of,
                "--sample", str(100 if smoke else 100000),
                "--seeds", *[str(s) for s in seed_list],
                "--n-boot", str(args.n_boot if not smoke else 100),
                "--algorithms", *ALGORITHMS,
                "--baseline", BASELINE,
                "--out-dir", str(origin_dir),
            ]
            print(f"[window-rolling] {oid} {start}..{end} as_of={as_of}", flush=True)
            rc = runner.main(cli)
            if rc != 0:
                raise RuntimeError(f"runner failed for {oid} with code {rc}")
            produced = sorted(origin_dir.glob("bench_*.json"))
            if not produced:
                raise RuntimeError(f"no JSON report for {oid}")
            manifest["runs"][oid] = {
                "start": start, "end": end, "as_of": as_of,
                "json": str(produced[-1]),
            }
    finally:
        windows["test"] = original_test

    token = f"{datetime.now().strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
    out = out_dir / f"window_rolling_manifest_{token}.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[window-rolling] manifest: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
