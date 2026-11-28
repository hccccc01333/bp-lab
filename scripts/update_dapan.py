"""Update the 大盘 snapshot, rebuild the prior, and report drift.

One command for the recurring loop:

1. scrape the public Camp hero-rank H5 (all/peak/top/event);
2. back up the previous prior;
3. rebuild ``data/processed/dapan_prior.parquet``;
4. compare old vs new and write ``reports/dapan_drift.json``;
5. refresh the Camp-vs-KPL validation.

Usage:
    python scripts/update_dapan.py
    python scripts/update_dapan.py --sleep 0.5 --no-events
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "data" / "processed" / "dapan_prior.parquet"
DAPAN_DIR = ROOT / "data" / "external" / "dapan"


def run(args: list[str]) -> None:
    print("[update]", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-I", *args], cwd=ROOT, check=True)


def latest_snapshot() -> Path:
    files = sorted(DAPAN_DIR.glob("camp_hero_rank_*.csv"))
    if not files:
        raise SystemExit("no dapan snapshot")
    return files[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", type=int, nargs="+", default=[1, 3, 4, 5])
    parser.add_argument("--sleep", type=float, default=0.4)
    parser.add_argument("--no-events", action="store_true")
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args()

    scrape = ["scripts/scrape_dapan.py", "--segments", *map(str, args.segments), "--sleep", str(args.sleep)]
    if args.no_events:
        scrape.append("--no-events")
    run(scrape)

    snapshot = latest_snapshot()
    stamp = datetime.now().strftime("%Y%m%d")
    old_prior = ROOT / "data" / "processed" / f"dapan_prior_{stamp}_prev.parquet"
    if PRIOR.exists():
        shutil.copy2(PRIOR, old_prior)
        print(f"[update] backed up previous prior -> {old_prior}")

    run(["scripts/build_dapan_prior.py", "--input", str(snapshot)])
    if old_prior.exists():
        run([
            "scripts/dapan_drift.py",
            "--old", str(old_prior),
            "--new", str(PRIOR),
            "--out", "reports/dapan_drift.json",
        ])
    if not args.no_validate:
        run(["scripts/validate_dapan.py"])

    print(f"[update] done; snapshot={snapshot}")


if __name__ == "__main__":
    main()
