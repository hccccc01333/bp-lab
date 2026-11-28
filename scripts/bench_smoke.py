"""CPU-only entry point for the unified KPL BP benchmark.

    python -I scripts/bench_smoke.py --sample 200 --seeds 42

``-I`` (isolated mode) does not put the script directory on ``sys.path``, so we
add ``src/`` explicitly.  No file outside ``reports/bench/`` is written.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.bench.runner import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
